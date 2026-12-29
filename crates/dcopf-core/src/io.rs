//! Zero-dependency RFC-4180 CSV parser (supporting multiline quoted headers/fields),
//! lightweight JSON serializer, and real EIA Form 860 / Form 923 empirical fleet loaders.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{DcopfError, Result};
use crate::linalg::NeumaierSum;

/// Parsed tabular CSV dataset with normalized header names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column headers (whitespace-normalized; embedded newlines collapsed to spaces).
    pub headers: Vec<String>,
    /// Data rows, each aligned to `headers`.
    pub rows: Vec<Vec<String>>,
}

/// Parses RFC-4180 CSV text into raw records, supporting commas, `""` escapes, and embedded
/// newlines inside double-quoted fields, with a fast byte-slice scan for unquoted fields.
fn parse_rfc4180_records(input: &str, source_name: &str) -> Result<Vec<Vec<String>>> {
    let text = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    let bytes = text.as_bytes();
    let len = bytes.len();
    let est_rows = bytes.iter().filter(|&&b| b == b'\n').count() + 1;
    let mut records: Vec<Vec<String>> = Vec::with_capacity(est_rows);
    let mut current_row: Vec<String> = Vec::new();
    let mut est_cols = 0usize;
    let mut field = String::new();
    let mut line_num = 1usize;
    let mut pos = 0usize;

    while pos < len {
        if bytes[pos] == b'"' {
            // Quoted RFC-4180 field.
            pos += 1;
            field.clear();
            let mut closed = false;
            while pos < len {
                let b = bytes[pos];
                if b == b'"' {
                    if pos + 1 < len && bytes[pos + 1] == b'"' {
                        field.push('"');
                        pos += 2;
                    } else {
                        pos += 1;
                        closed = true;
                        break;
                    }
                } else {
                    let start = pos;
                    while pos < len && bytes[pos] != b'"' {
                        if bytes[pos] == b'\n' {
                            line_num += 1;
                        }
                        pos += 1;
                    }
                    field.push_str(&text[start..pos]);
                }
            }
            if !closed {
                return Err(DcopfError::ParseError {
                    source_name: source_name.to_string(),
                    line: line_num,
                    detail: String::from("unterminated quoted CSV field at EOF"),
                });
            }
            current_row.push(std::mem::take(&mut field));
            if pos < len {
                match bytes[pos] {
                    b',' => {
                        pos += 1;
                        if pos == len {
                            current_row.push(String::new());
                        }
                    }
                    b'\r' => {
                        pos += 1;
                        if pos < len && bytes[pos] == b'\n' {
                            pos += 1;
                        }
                        line_num += 1;
                        if !(current_row.len() == 1 && current_row[0].trim().is_empty()) {
                            est_cols = est_cols.max(current_row.len());
                            records.push(std::mem::replace(
                                &mut current_row,
                                Vec::with_capacity(est_cols),
                            ));
                        } else {
                            current_row.clear();
                        }
                    }
                    b'\n' => {
                        pos += 1;
                        line_num += 1;
                        if !(current_row.len() == 1 && current_row[0].trim().is_empty()) {
                            est_cols = est_cols.max(current_row.len());
                            records.push(std::mem::replace(
                                &mut current_row,
                                Vec::with_capacity(est_cols),
                            ));
                        } else {
                            current_row.clear();
                        }
                    }
                    _ => {}
                }
            }
        } else {
            // Unquoted field: direct byte-slice scan to next `,`, `\r`, or `\n`.
            let start = pos;
            while pos < len && !matches!(bytes[pos], b',' | b'\r' | b'\n') {
                pos += 1;
            }
            current_row.push(text[start..pos].to_string());
            if pos < len {
                match bytes[pos] {
                    b',' => {
                        pos += 1;
                        if pos == len {
                            current_row.push(String::new());
                        }
                    }
                    b'\r' => {
                        pos += 1;
                        if pos < len && bytes[pos] == b'\n' {
                            pos += 1;
                        }
                        line_num += 1;
                        if !(current_row.len() == 1 && current_row[0].trim().is_empty()) {
                            est_cols = est_cols.max(current_row.len());
                            records.push(std::mem::replace(
                                &mut current_row,
                                Vec::with_capacity(est_cols),
                            ));
                        } else {
                            current_row.clear();
                        }
                    }
                    b'\n' => {
                        pos += 1;
                        line_num += 1;
                        if !(current_row.len() == 1 && current_row[0].trim().is_empty()) {
                            est_cols = est_cols.max(current_row.len());
                            records.push(std::mem::replace(
                                &mut current_row,
                                Vec::with_capacity(est_cols),
                            ));
                        } else {
                            current_row.clear();
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !current_row.is_empty() && !(current_row.len() == 1 && current_row[0].trim().is_empty()) {
        records.push(current_row);
    }

    Ok(records)
}

fn normalize_header(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl CsvTable {
    /// Parses RFC-4180 CSV text (handling quoted commas, escaped quotes `""`, and
    /// embedded newlines within quoted fields), optionally skipping `skip_banner_lines`
    /// top records before the column header row (e.g., `1` for Form EIA-860 Schedule 3).
    pub fn parse_str(input: &str, source_name: &str, skip_banner_lines: usize) -> Result<Self> {
        let mut records = parse_rfc4180_records(input, source_name)?;
        if records.len() <= skip_banner_lines {
            return Err(DcopfError::ParseError {
                source_name: source_name.to_string(),
                line: 1,
                detail: format!(
                    "expected header after {skip_banner_lines} banner record(s), found only {} record(s)",
                    records.len()
                ),
            });
        }
        let mut rest = records.split_off(skip_banner_lines);
        let raw_headers = rest.remove(0);
        let headers: Vec<String> = raw_headers.iter().map(|h| normalize_header(h)).collect();
        Ok(Self {
            headers,
            rows: rest,
        })
    }

    /// Reads and parses a CSV file from disk.
    pub fn from_path(path: &Path, skip_banner_lines: usize) -> Result<Self> {
        let content = fs::read_to_string(path).map_err(|e| DcopfError::IoError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let name = path.display().to_string();
        Self::parse_str(&content, &name, skip_banner_lines)
    }

    /// Returns the 0-based column index matching `header_name`.
    #[must_use]
    pub fn column_index(&self, header_name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == header_name)
    }

    /// Extracts an entire column as finite `f64` values by header name.
    pub fn column_f64(&self, header_name: &str) -> Result<Vec<f64>> {
        let col = self
            .column_index(header_name)
            .ok_or_else(|| DcopfError::ParseError {
                source_name: String::from("CsvTable::column_f64"),
                line: 1,
                detail: format!("unknown column '{header_name}'"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            let parsed = if raw.contains(',') {
                raw.replace(',', "").parse::<f64>()
            } else {
                raw.parse::<f64>()
            };
            let val = parsed.map_err(|_| DcopfError::ParseError {
                source_name: String::from("CsvTable::column_f64"),
                line: idx + 2,
                detail: format!("failed to parse '{raw}' as f64 in column '{header_name}'"),
            })?;
            if !val.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "CsvTable::column_f64",
                    value: val,
                });
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts an entire column as `i64` values by header name.
    pub fn column_i64(&self, header_name: &str) -> Result<Vec<i64>> {
        let col = self
            .column_index(header_name)
            .ok_or_else(|| DcopfError::ParseError {
                source_name: String::from("CsvTable::column_i64"),
                line: 1,
                detail: format!("unknown column '{header_name}'"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            let parsed = if raw.contains(',') {
                raw.replace(',', "").parse::<i64>()
            } else {
                raw.parse::<i64>()
            };
            let val = parsed.map_err(|_| DcopfError::ParseError {
                source_name: String::from("CsvTable::column_i64"),
                line: idx + 2,
                detail: format!("failed to parse '{raw}' as i64 in column '{header_name}'"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts an entire column as trimmed `String` values by header name.
    pub fn column_strings(&self, header_name: &str) -> Result<Vec<String>> {
        let col = self
            .column_index(header_name)
            .ok_or_else(|| DcopfError::ParseError {
                source_name: String::from("CsvTable::column_strings"),
                line: 1,
                detail: format!("unknown column '{header_name}'"),
            })?;
        Ok(self
            .rows
            .iter()
            .map(|r| {
                r.get(col)
                    .map(String::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string()
            })
            .collect())
    }
}

/// Fast zero-dependency streaming RFC-4180 CSV reader over any [`BufRead`] source.
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    source_name: String,
    headers: Vec<String>,
    line_num: usize,
    eof: bool,
}

impl CsvStreamReader<BufReader<File>> {
    /// Opens a file path for streaming row-by-row RFC-4180 CSV parsing.
    pub fn open_path(path: &Path, skip_banner_lines: usize) -> Result<Self> {
        let file = File::open(path).map_err(|e| DcopfError::IoError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })?;
        Self::new(
            BufReader::new(file),
            path.display().to_string(),
            skip_banner_lines,
        )
    }
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Wraps any [`BufRead`] stream, skipping `skip_banner_lines` records and reading the header record.
    pub fn new(mut reader: R, source_name: String, skip_banner_lines: usize) -> Result<Self> {
        let mut line_num = 1usize;
        let mut eof = false;
        for _ in 0..skip_banner_lines {
            let rec = Self::read_next_record(&mut reader, &source_name, &mut line_num, &mut eof)?;
            if rec.is_none() {
                return Err(DcopfError::ParseError {
                    source_name,
                    line: line_num,
                    detail: String::from("unexpected EOF while skipping banner lines"),
                });
            }
        }
        let Some(raw_headers) =
            Self::read_next_record(&mut reader, &source_name, &mut line_num, &mut eof)?
        else {
            return Err(DcopfError::ParseError {
                source_name,
                line: line_num,
                detail: String::from("empty CSV stream (missing header row)"),
            });
        };
        let headers = raw_headers
            .into_iter()
            .enumerate()
            .map(|(i, h)| {
                let s = if i == 0 {
                    h.strip_prefix('\u{FEFF}').unwrap_or(&h)
                } else {
                    &h
                };
                normalize_header(s)
            })
            .collect();

        Ok(Self {
            reader,
            source_name,
            headers,
            line_num,
            eof,
        })
    }

    /// Normalized header column names.
    #[must_use]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Returns the 0-based column index matching `header_name`.
    #[must_use]
    pub fn column_index(&self, header_name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == header_name)
    }

    /// Reads the next non-empty CSV data record (`Ok(None)` at EOF).
    pub fn next_row(&mut self) -> Result<Option<Vec<String>>> {
        Self::read_next_record(
            &mut self.reader,
            &self.source_name,
            &mut self.line_num,
            &mut self.eof,
        )
    }

    fn read_next_record(
        reader: &mut R,
        source_name: &str,
        line_num: &mut usize,
        eof: &mut bool,
    ) -> Result<Option<Vec<String>>> {
        if *eof {
            return Ok(None);
        }
        let mut row: Vec<String> = Vec::new();
        let mut field = String::new();
        let mut in_quotes = false;
        let mut line_buf = String::new();

        loop {
            line_buf.clear();
            let bytes = reader
                .read_line(&mut line_buf)
                .map_err(|e| DcopfError::IoError {
                    context: source_name.to_string(),
                    detail: e.to_string(),
                })?;
            if bytes == 0 {
                *eof = true;
                if in_quotes {
                    return Err(DcopfError::ParseError {
                        source_name: source_name.to_string(),
                        line: *line_num,
                        detail: String::from("unterminated quoted CSV field at EOF"),
                    });
                }
                if !field.is_empty() || !row.is_empty() {
                    row.push(field);
                    if !(row.len() == 1 && row[0].trim().is_empty()) {
                        return Ok(Some(row));
                    }
                }
                return Ok(None);
            }

            let mut chars = line_buf.chars().peekable();
            while let Some(ch) = chars.next() {
                if in_quotes {
                    if ch == '"' {
                        if chars.peek() == Some(&'"') {
                            let _ = chars.next();
                            field.push('"');
                        } else {
                            in_quotes = false;
                        }
                    } else {
                        if ch == '\n' {
                            *line_num += 1;
                        }
                        field.push(ch);
                    }
                } else {
                    match ch {
                        '"' if field.is_empty() => {
                            in_quotes = true;
                        }
                        ',' => {
                            row.push(std::mem::take(&mut field));
                        }
                        '\r' => {
                            if chars.peek() == Some(&'\n') {
                                let _ = chars.next();
                            }
                            *line_num += 1;
                            row.push(std::mem::take(&mut field));
                            if !(row.len() == 1 && row[0].trim().is_empty()) {
                                return Ok(Some(row));
                            }
                            row.clear();
                        }
                        '\n' => {
                            *line_num += 1;
                            row.push(std::mem::take(&mut field));
                            if !(row.len() == 1 && row[0].trim().is_empty()) {
                                return Ok(Some(row));
                            }
                            row.clear();
                        }
                        other => field.push(other),
                    }
                }
            }
        }
    }
}

/// Minimal zero-dependency JSON AST for structured CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (serialized as finite decimal or `null` if non-finite).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object entries.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value into compact JSON text.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut buf = String::new();
        self.write_compact(&mut buf);
        buf
    }

    /// Serializes this value into 2-space indented pretty JSON text.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        let mut buf = String::new();
        self.write_pretty(&mut buf, 0);
        buf
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        let pad = " ".repeat(indent);
        let inner_pad = " ".repeat(indent + 2);
        match self {
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) => {
                self.write_compact(out);
            }
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&inner_pad);
                    item.write_pretty(out, indent + 2);
                }
                out.push('\n');
                out.push_str(&pad);
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&inner_pad);
                    Self::String(k.clone()).write_compact(out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                }
                out.push('\n');
                out.push_str(&pad);
                out.push('}');
            }
        }
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    out.push_str(&format!("{x}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            out.push_str(&format!("\\u{:04x}", c as u32));
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    Self::String(k.clone()).write_compact(out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }
}

/// Single operable generator record parsed from U.S. EIA Form 860 Schedule 3.
#[derive(Debug, Clone, PartialEq)]
pub struct Eia860Generator {
    /// EIA Plant Code (join key to Form 923 `Plant Id`).
    pub plant_code: u32,
    /// Two-letter U.S. state abbreviation.
    pub state: String,
    /// Unit-level generator identifier within the plant.
    pub generator_id: String,
    /// EIA Technology description (e.g., `"Natural Gas Fired Combined Cycle"`).
    pub technology: String,
    /// EIA Prime Mover code (e.g., `"CA"`, `"CT"`, `"ST"`, `"PV"`, `"WT"`, `"HY"`).
    pub prime_mover: String,
    /// Primary fuel code (`Energy Source 1`, e.g., `"NG"`, `"BIT"`, `"SUB"`, `"SUN"`, `"WND"`, `"WAT"`).
    pub fuel_code: String,
    /// Operating status code (`"OP"`, `"SB"`, etc.).
    pub status: String,
    /// Nameplate capacity in MW.
    pub nameplate_mw: f64,
    /// Net summer capacity in MW (falls back to nameplate when absent).
    pub summer_mw: f64,
    /// Minimum stable operating load in MW (`0.0` when unreported).
    pub min_load_mw: f64,
}

/// Single plant–prime-mover–fuel operational record parsed from U.S. EIA Form 923.
#[derive(Debug, Clone, PartialEq)]
pub struct Eia923PlantFuel {
    /// EIA Plant Id.
    pub plant_id: u32,
    /// Two-letter state abbreviation.
    pub state: String,
    /// NERC region code.
    pub nerc_region: String,
    /// Balancing authority code.
    pub balancing_authority: String,
    /// Reported prime mover code.
    pub prime_mover: String,
    /// Reported fuel type code.
    pub fuel_code: String,
    /// Annual electric fuel consumption in MMBtu.
    pub elec_fuel_mmbtu: f64,
    /// Annual net electrical generation in MWh.
    pub net_gen_mwh: f64,
    /// Monthly net generation profile (January..December) in MWh.
    pub monthly_net_gen_mwh: [f64; 12],
    /// Empirical heat rate $\text{MMBtu}/\text{MWh}$, if valid thermal generation.
    pub empirical_heat_rate: Option<f64>,
}

/// Transparent fuel price (\$/MMBtu) and variable O&M (\$/MWh) assumptions used to
/// map empirical EIA Form 860/923 heat rates into short-run marginal generation costs.
#[derive(Debug, Clone, PartialEq)]
pub struct FuelPriceAssumption {
    /// Natural gas delivered price (\$/MMBtu, e.g., Henry Hub + basis).
    pub natural_gas_per_mmbtu: f64,
    /// Bituminous coal delivered price (\$/MMBtu).
    pub bituminous_coal_per_mmbtu: f64,
    /// Subbituminous / lignite coal delivered price (\$/MMBtu).
    pub subbituminous_coal_per_mmbtu: f64,
    /// Distillate / residual fuel oil price (\$/MMBtu).
    pub petroleum_per_mmbtu: f64,
    /// Nuclear fuel + VOM marginal cost (\$/MWh).
    pub nuclear_per_mwh: f64,
    /// Biomass / landfill gas price (\$/MMBtu).
    pub biomass_per_mmbtu: f64,
    /// Default variable O&M (\$/MWh) for combined-cycle gas units.
    pub vom_ccgt_per_mwh: f64,
    /// Default variable O&M (\$/MWh) for simple-cycle gas turbines / oil peakers.
    pub vom_ct_per_mwh: f64,
    /// Default variable O&M (\$/MWh) for steam coal units.
    pub vom_coal_per_mwh: f64,
    /// Default variable O&M (\$/MWh) for zero-fuel wind/solar/hydro units.
    pub vom_renewable_per_mwh: f64,
}

impl Default for FuelPriceAssumption {
    fn default() -> Self {
        Self {
            natural_gas_per_mmbtu: 3.50,
            bituminous_coal_per_mmbtu: 2.50,
            subbituminous_coal_per_mmbtu: 2.10,
            petroleum_per_mmbtu: 16.50,
            nuclear_per_mwh: 8.50,
            biomass_per_mmbtu: 2.00,
            vom_ccgt_per_mwh: 2.50,
            vom_ct_per_mwh: 5.00,
            vom_coal_per_mwh: 4.50,
            vom_renewable_per_mwh: 0.0,
        }
    }
}

/// Calibrated real-world generator cost profile joined from EIA Form 860 and Form 923.
#[derive(Debug, Clone, PartialEq)]
pub struct EiaCalibratedUnit {
    /// EIA Plant Code.
    pub plant_code: u32,
    /// Unit identifier.
    pub generator_id: String,
    /// Primary fuel code.
    pub fuel_code: String,
    /// Prime mover code.
    pub prime_mover: String,
    /// Technology label.
    pub technology: String,
    /// Summer capacity in MW.
    pub capacity_mw: f64,
    /// Minimum stable load in MW.
    pub min_load_mw: f64,
    /// Empirical heat rate (MMBtu/MWh; `0.0` for zero-fuel renewables).
    pub heat_rate_mmbtu_per_mwh: f64,
    /// Derived short-run marginal cost (\$/MWh).
    pub marginal_cost_per_mwh: f64,
}

/// Aggregate empirical calibration summary across the matched EIA fleet.
#[derive(Debug, Clone, PartialEq)]
pub struct EiaFleetSummary {
    /// Total EIA-860 operable records parsed.
    pub raw_eia860_count: usize,
    /// Total EIA-923 plant-fuel records parsed.
    pub raw_eia923_count: usize,
    /// Matched and calibrated units ordered by marginal cost.
    pub units: Vec<EiaCalibratedUnit>,
    /// Total matched nameplate/summer capacity (MW).
    pub total_capacity_mw: f64,
    /// Capacity-weighted mean marginal cost (\$/MWh).
    pub weighted_mean_mc: f64,
}

fn parse_eia_f64(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed.eq_ignore_ascii_case("nm")
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("n/a")
    {
        return None;
    }
    let cleaned = if trimmed.contains(',') {
        trimmed.replace(',', "")
    } else {
        trimmed.to_string()
    };
    let v = cleaned.parse::<f64>().ok()?;
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

fn parse_eia_u32(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if let Ok(v) = trimmed.parse::<u32>() {
        return Some(v);
    }
    let f = parse_eia_f64(trimmed)?;
    if f >= 0.0 && f <= (u32::MAX as f64) {
        Some(f.round() as u32)
    } else {
        None
    }
}

fn get_cell(row: &[String], idx: Option<usize>) -> &str {
    idx.and_then(|i| row.get(i))
        .map(String::as_str)
        .unwrap_or("")
        .trim()
}

fn is_zero_fuel_renewable(fuel: &str) -> bool {
    matches!(
        fuel.trim().to_ascii_uppercase().as_str(),
        "SUN" | "WND" | "WAT" | "MWH" | "GEO"
    )
}

/// Loads real EIA Form 860 Schedule 3 generator records from CSV via streaming reader.
pub fn load_eia860_csv(path: &Path) -> Result<Vec<Eia860Generator>> {
    // Peek first line to auto-detect whether line 1 is the EIA-860 Schedule 3 title banner.
    let skip = {
        let f = File::open(path).map_err(|e| DcopfError::IoError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let mut br = BufReader::new(f);
        let mut first_line = String::new();
        let _ = br
            .read_line(&mut first_line)
            .map_err(|e| DcopfError::IoError {
                context: path.display().to_string(),
                detail: e.to_string(),
            })?;
        if first_line.contains("Plant Code") {
            0
        } else {
            1
        }
    };
    let name = path.display().to_string();
    let mut reader = CsvStreamReader::open_path(path, skip)?;

    let idx_plant = reader
        .column_index("Plant Code")
        .ok_or_else(|| DcopfError::ParseError {
            source_name: name.clone(),
            line: skip + 1,
            detail: String::from("missing required column 'Plant Code'"),
        })?;
    let idx_state = reader.column_index("State");
    let idx_gen_id = reader.column_index("Generator ID");
    let idx_tech = reader.column_index("Technology");
    let idx_pm = reader.column_index("Prime Mover");
    let idx_fuel = reader.column_index("Energy Source 1");
    let idx_status = reader.column_index("Status");
    let idx_nameplate = reader.column_index("Nameplate Capacity (MW)");
    let idx_summer = reader.column_index("Summer Capacity (MW)");
    let idx_minload = reader.column_index("Minimum Load (MW)");

    let mut out = Vec::new();
    while let Some(row) = reader.next_row()? {
        let Some(plant_code) = parse_eia_u32(get_cell(&row, Some(idx_plant))) else {
            continue;
        };
        let nameplate_mw = parse_eia_f64(get_cell(&row, idx_nameplate)).unwrap_or(0.0);
        let summer_mw = parse_eia_f64(get_cell(&row, idx_summer)).unwrap_or(nameplate_mw);
        let min_load_mw = parse_eia_f64(get_cell(&row, idx_minload))
            .unwrap_or(0.0)
            .clamp(0.0, summer_mw.max(0.0));

        out.push(Eia860Generator {
            plant_code,
            state: get_cell(&row, idx_state).to_string(),
            generator_id: get_cell(&row, idx_gen_id).to_string(),
            technology: get_cell(&row, idx_tech).to_string(),
            prime_mover: get_cell(&row, idx_pm).to_string(),
            fuel_code: get_cell(&row, idx_fuel).to_string(),
            status: get_cell(&row, idx_status).to_string(),
            nameplate_mw,
            summer_mw,
            min_load_mw,
        });
    }
    Ok(out)
}

/// Loads real EIA Form 923 Schedule 2/3/5 plant-fuel records from CSV via streaming reader.
pub fn load_eia923_csv(path: &Path) -> Result<Vec<Eia923PlantFuel>> {
    let name = path.display().to_string();
    let mut reader = CsvStreamReader::open_path(path, 0)?;

    let idx_plant = reader
        .column_index("Plant Id")
        .ok_or_else(|| DcopfError::ParseError {
            source_name: name.clone(),
            line: 1,
            detail: String::from("missing required column 'Plant Id'"),
        })?;
    let idx_state = reader.column_index("Plant State");
    let idx_nerc = reader.column_index("NERC Region");
    let idx_ba = reader.column_index("Balancing Authority Code");
    let idx_pm = reader.column_index("Reported Prime Mover");
    let idx_fuel = reader.column_index("Reported Fuel Type Code");
    let idx_mmbtu = reader.column_index("Elec Fuel Consumption MMBtu");
    let idx_netgen = reader.column_index("Net Generation (Megawatthours)");

    const MONTH_COLS: [&str; 12] = [
        "Netgen January",
        "Netgen February",
        "Netgen March",
        "Netgen April",
        "Netgen May",
        "Netgen June",
        "Netgen July",
        "Netgen August",
        "Netgen September",
        "Netgen October",
        "Netgen November",
        "Netgen December",
    ];
    let month_idx: [Option<usize>; 12] = MONTH_COLS.map(|m| reader.column_index(m));

    let mut out = Vec::new();
    while let Some(row) = reader.next_row()? {
        let Some(plant_id) = parse_eia_u32(get_cell(&row, Some(idx_plant))) else {
            continue;
        };
        let fuel_code = get_cell(&row, idx_fuel).to_string();
        let elec_fuel_mmbtu = parse_eia_f64(get_cell(&row, idx_mmbtu)).unwrap_or(0.0);
        let net_gen_mwh = parse_eia_f64(get_cell(&row, idx_netgen)).unwrap_or(0.0);

        let mut monthly = [0.0f64; 12];
        for (m, &col) in month_idx.iter().enumerate() {
            monthly[m] = parse_eia_f64(get_cell(&row, col)).unwrap_or(0.0);
        }

        let empirical_heat_rate = if is_zero_fuel_renewable(&fuel_code) {
            if net_gen_mwh > 0.0 {
                Some(0.0)
            } else {
                None
            }
        } else if net_gen_mwh > 100.0 && elec_fuel_mmbtu > 0.0 {
            let hr = elec_fuel_mmbtu / net_gen_mwh;
            if (3.0..=25.0).contains(&hr) {
                Some(hr)
            } else {
                None
            }
        } else {
            None
        };

        out.push(Eia923PlantFuel {
            plant_id,
            state: get_cell(&row, idx_state).to_string(),
            nerc_region: get_cell(&row, idx_nerc).to_string(),
            balancing_authority: get_cell(&row, idx_ba).to_string(),
            prime_mover: get_cell(&row, idx_pm).to_string(),
            fuel_code,
            elec_fuel_mmbtu,
            net_gen_mwh,
            monthly_net_gen_mwh: monthly,
            empirical_heat_rate,
        });
    }
    Ok(out)
}

fn median_of(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

fn compute_marginal_cost(
    fuel: &str,
    prime_mover: &str,
    heat_rate: f64,
    prices: &FuelPriceAssumption,
) -> f64 {
    let f = fuel.trim().to_ascii_uppercase();
    let pm = prime_mover.trim().to_ascii_uppercase();
    if is_zero_fuel_renewable(&f) {
        return prices.vom_renewable_per_mwh;
    }
    if f == "NUC" {
        return prices.nuclear_per_mwh;
    }
    match f.as_str() {
        "NG" | "OG" | "BFG" => {
            let vom = if matches!(pm.as_str(), "CA" | "CC" | "CS" | "CT") {
                prices.vom_ccgt_per_mwh
            } else {
                prices.vom_ct_per_mwh
            };
            heat_rate * prices.natural_gas_per_mmbtu + vom
        }
        "BIT" | "RC" | "WC" | "ANT" => {
            heat_rate * prices.bituminous_coal_per_mmbtu + prices.vom_coal_per_mwh
        }
        "SUB" | "LIG" | "SGC" => {
            heat_rate * prices.subbituminous_coal_per_mmbtu + prices.vom_coal_per_mwh
        }
        "DFO" | "RFO" | "KER" | "JF" | "PC" | "WO" | "PET" => {
            heat_rate * prices.petroleum_per_mmbtu + prices.vom_ct_per_mwh
        }
        "LFG" | "OBG" | "WDS" | "AB" | "BLQ" | "MSW" | "OBS" | "SLW" | "WDL" => {
            heat_rate * prices.biomass_per_mmbtu + prices.vom_coal_per_mwh
        }
        _ => heat_rate * prices.natural_gas_per_mmbtu + prices.vom_ct_per_mwh,
    }
}

/// Joins EIA Form 860 and Form 923 records to compute empirical heat rates and
/// short-run marginal cost merit-order curves.
pub fn calibrate_eia_fleet(
    eia860: &[Eia860Generator],
    eia923: &[Eia923PlantFuel],
    prices: &FuelPriceAssumption,
) -> Result<EiaFleetSummary> {
    if eia860.is_empty() {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "calibrate_eia_fleet (eia860)",
            required: 1,
            actual: 0,
        });
    }

    // Index EIA-923 empirical heat rates by (plant_id, prime_mover, fuel), (plant_id, fuel),
    // and aggregate fuel-class medians.
    let mut exact_hr: HashMap<(u32, String, String), (f64, f64)> = HashMap::new(); // (sum_mmbtu, sum_mwh)
    let mut plant_fuel_hr: HashMap<(u32, String), (f64, f64)> = HashMap::new();
    let mut fuel_hrs: HashMap<String, Vec<f64>> = HashMap::new();

    for rec in eia923 {
        let Some(hr) = rec.empirical_heat_rate else {
            continue;
        };
        let pm = rec.prime_mover.trim().to_ascii_uppercase();
        let fuel = rec.fuel_code.trim().to_ascii_uppercase();
        if !is_zero_fuel_renewable(&fuel) && rec.net_gen_mwh > 0.0 {
            let e1 = exact_hr
                .entry((rec.plant_id, pm, fuel.clone()))
                .or_insert((0.0, 0.0));
            e1.0 += rec.elec_fuel_mmbtu;
            e1.1 += rec.net_gen_mwh;

            let e2 = plant_fuel_hr
                .entry((rec.plant_id, fuel.clone()))
                .or_insert((0.0, 0.0));
            e2.0 += rec.elec_fuel_mmbtu;
            e2.1 += rec.net_gen_mwh;

            fuel_hrs.entry(fuel).or_default().push(hr);
        }
    }

    let mut fuel_median_hr: HashMap<String, f64> = HashMap::new();
    for (fuel, mut vals) in fuel_hrs {
        if let Some(med) = median_of(&mut vals) {
            fuel_median_hr.insert(fuel, med);
        }
    }

    let mut units = Vec::new();
    let mut cap_sum = NeumaierSum::new();
    let mut weighted_mc_num = NeumaierSum::new();

    for g in eia860 {
        let cap = if g.summer_mw > 0.0 {
            g.summer_mw
        } else {
            g.nameplate_mw
        };
        if cap <= 0.0 {
            continue;
        }
        let fuel = g.fuel_code.trim().to_ascii_uppercase();
        let pm = g.prime_mover.trim().to_ascii_uppercase();

        let hr_opt = if is_zero_fuel_renewable(&fuel) || fuel == "NUC" {
            Some(0.0)
        } else if let Some(&(mmbtu, mwh)) = exact_hr.get(&(g.plant_code, pm.clone(), fuel.clone()))
        {
            let hr = mmbtu / mwh;
            if (3.0..=25.0).contains(&hr) {
                Some(hr)
            } else {
                fuel_median_hr.get(&fuel).copied()
            }
        } else if let Some(&(mmbtu, mwh)) = plant_fuel_hr.get(&(g.plant_code, fuel.clone())) {
            let hr = mmbtu / mwh;
            if (3.0..=25.0).contains(&hr) {
                Some(hr)
            } else {
                fuel_median_hr.get(&fuel).copied()
            }
        } else {
            fuel_median_hr.get(&fuel).copied()
        };

        let Some(hr) = hr_opt else {
            continue;
        };

        let mc = compute_marginal_cost(&fuel, &pm, hr, prices);
        cap_sum.add(cap);
        weighted_mc_num.add(cap * mc);

        units.push(EiaCalibratedUnit {
            plant_code: g.plant_code,
            generator_id: g.generator_id.clone(),
            fuel_code: fuel,
            prime_mover: pm,
            technology: g.technology.clone(),
            capacity_mw: cap,
            min_load_mw: g.min_load_mw.clamp(0.0, cap),
            heat_rate_mmbtu_per_mwh: hr,
            marginal_cost_per_mwh: mc,
        });
    }

    units.sort_by(|a, b| {
        a.marginal_cost_per_mwh
            .total_cmp(&b.marginal_cost_per_mwh)
            .then_with(|| a.plant_code.cmp(&b.plant_code))
            .then_with(|| a.generator_id.cmp(&b.generator_id))
    });

    let total_capacity_mw = cap_sum.total();
    let weighted_mean_mc = if total_capacity_mw > 0.0 {
        weighted_mc_num.total() / total_capacity_mw
    } else {
        0.0
    };

    Ok(EiaFleetSummary {
        raw_eia860_count: eia860.len(),
        raw_eia923_count: eia923.len(),
        units,
        total_capacity_mw,
        weighted_mean_mc,
    })
}
