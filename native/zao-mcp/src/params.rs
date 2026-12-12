use rmcp::schemars::{self, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    /// One SMILES per item, up to 2,048 bytes each. No titles or whitespace.
    pub smiles: Vec<String>,
    /// Optional molecule names in the same order.
    pub names: Option<Vec<String>>,
}

impl Batch {
    pub fn check(&self, maximum: usize) -> Result<(), String> {
        if !(1..=maximum).contains(&self.smiles.len()) {
            return Err(format!("Supply 1–{maximum} SMILES."));
        }
        for s in &self.smiles {
            check_smiles(s)?;
        }
        if let Some(names) = &self.names
            && (names.len() != self.smiles.len()
                || names
                    .iter()
                    .any(|n| n.len() > 128 || n.chars().any(char::is_control)))
        {
            return Err(
                "Names must align with SMILES and be single-line strings up to 128 bytes.".into(),
            );
        }
        Ok(())
    }
}

pub fn check_smiles(s: &str) -> Result<(), String> {
    if s.is_empty() || s.len() > 2048 || !s.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("Use a single nonempty SMILES up to 2048 bytes without whitespace.".into());
    }
    Ok(())
}

pub fn check_library(stem: &str) -> Result<(), String> {
    if stem.trim().is_empty()
        || stem.len() > 255
        || stem == "."
        || stem.contains("..")
        || stem.contains(['/', '\\', ':', '%', '?', '#'])
        || stem.chars().any(char::is_control)
    {
        return Err("Provide the library stem from zao_libraries.".into());
    }
    Ok(())
}

pub fn conformers(count: Option<u8>) -> Result<u8, String> {
    match count.unwrap_or(10) {
        n @ 1..=10 => Ok(n),
        _ => Err("num_conformers must be 1–10.".into()),
    }
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Preflight {
    #[serde(flatten)]
    pub batch: Batch,
    /// Optional scalar targets, one per molecule. Use null for missing values.
    pub y: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Analysis {
    #[serde(flatten)]
    pub batch: Batch,
    /// Optional reference SMILES for Morgan/Tanimoto similarity.
    pub query: Option<String>,
    /// Optional SMARTS substructure pattern.
    pub smarts: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Conformers {
    pub smiles: String,
    /// Number of trial conformers, 1–8. Default 3.
    pub count: Option<u8>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Libraries {
    /// Zero-based offset into the newest-first list.
    pub offset: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Molecules {
    /// Library stem from zao_libraries.
    pub library: String,
    /// Optional name substring.
    pub q: Option<String>,
    pub offset: Option<u32>,
    /// 1–50, default 20.
    pub limit: Option<u8>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Job {
    /// The 10-digit hexadecimal identifier returned at submission.
    pub job_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Encode {
    #[serde(flatten)]
    pub batch: Batch,
    /// 1–10, default 10.
    pub num_conformers: Option<u8>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Search {
    /// Library stem from zao_libraries.
    pub library: String,
    /// Zero-based index from zao_molecules. Omit for a new SMILES.
    pub query_index: Option<u32>,
    /// New molecule to encode. Omit for an in-library query.
    pub query_smiles: Option<String>,
    /// 1–50, default 10.
    pub top_k: Option<u8>,
    /// For a new SMILES use the library's conformer count, 1–10. Default 10.
    pub num_conformers: Option<u8>,
}
