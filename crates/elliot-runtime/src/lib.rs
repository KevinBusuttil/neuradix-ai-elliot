//! Elliot M0 scalar CPU reference. See docs/model-format.md for the equations.
//!
//! The retained token state has fixed capacity. This is not a hard process-RAM
//! limit: weights, step temporaries, JSON loading, allocators and callers also
//! consume memory. This implementation favors auditability over throughput.

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub vocab_size: usize,
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub window_size: usize,
    pub recurrent_steps: usize,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2
            || self.embedding_dim == 0
            || self.hidden_dim == 0
            || self.window_size == 0
            || self.recurrent_steps == 0
        {
            return Err(Error(
                "configuration dimensions/depth must be positive; vocab_size >= 2".into(),
            ));
        }
        self.parameter_count()?;
        self.state_payload_bytes()?;
        Ok(())
    }

    pub fn parameter_count(&self) -> Result<usize> {
        let mut count = 0usize;
        for (_, shape) in self.weight_shapes() {
            let size = checked_product(&shape)?;
            count = count.checked_add(size).ok_or_else(overflow)?;
        }
        count.checked_mul(4).ok_or_else(overflow)?;
        Ok(count)
    }

    pub fn state_payload_bytes(&self) -> Result<usize> {
        self.window_size
            .checked_mul(self.hidden_dim)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(self.hidden_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)
    }

    fn weight_shapes(&self) -> Vec<(&'static str, Vec<usize>)> {
        let (v, e, d) = (self.vocab_size, self.embedding_dim, self.hidden_dim);
        vec![
            ("embedding", vec![v, e]),
            ("projection", vec![e, d]),
            ("query", vec![d, d]),
            ("key", vec![d, d]),
            ("value", vec![d, d]),
            ("gate_input", vec![d, d]),
            ("gate_hidden", vec![d, d]),
            ("gate_bias", vec![d]),
            ("candidate_input", vec![d, d]),
            ("candidate_hidden", vec![d, d]),
            ("candidate_bias", vec![d]),
            ("output_bias", vec![v]),
        ]
    }
}

fn overflow() -> Error {
    Error("configuration tensor size overflows the address space".into())
}

fn checked_product(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d).ok_or_else(overflow))
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    pub format: String,
    pub config: Config,
    #[serde(deserialize_with = "unique_weights")]
    pub weights: BTreeMap<String, Tensor>,
}

fn unique_weights<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, Tensor>, D::Error>
where
    D: Deserializer<'de>,
{
    struct WeightsVisitor;
    impl<'de> Visitor<'de> for WeightsVisitor {
        type Value = BTreeMap<String, Tensor>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a map of uniquely named tensors")
        }

        fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            let mut weights = BTreeMap::new();
            while let Some((name, tensor)) = map.next_entry::<String, Tensor>()? {
                if weights.insert(name.clone(), tensor).is_some() {
                    return Err(de::Error::custom(format!("duplicate tensor name: {name}")));
                }
            }
            Ok(weights)
        }
    }
    deserializer.deserialize_map(WeightsVisitor)
}

/// A separate instance is needed for each independent sequence/session.
#[derive(Debug, Clone)]
pub struct State {
    hidden: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    window_size: usize,
    filled: usize,
    next: usize,
}

impl State {
    pub fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
        self.keys.fill(0.0);
        self.values.fill(0.0);
        self.filled = 0;
        self.next = 0;
    }

    /// Numeric payload only; not Rust object sizes, allocations or process RSS.
    pub fn payload_bytes(&self) -> usize {
        4 * (self.hidden.len() + self.keys.len() + self.values.len())
    }
}

#[derive(Debug)]
pub struct Model {
    config: Config,
    weights: BTreeMap<String, Tensor>,
}

impl Model {
    pub fn from_checkpoint(checkpoint: Checkpoint) -> Result<Self> {
        if checkpoint.format != "elliot-m0-v1" {
            return Err(Error(format!(
                "unsupported checkpoint format: {}",
                checkpoint.format
            )));
        }
        checkpoint.config.validate()?;
        let shapes = checkpoint.config.weight_shapes();
        if checkpoint.weights.len() != shapes.len() {
            return Err(Error(
                "checkpoint must contain exactly the 12 specified tensors".into(),
            ));
        }
        for (name, shape) in shapes {
            let tensor = checkpoint
                .weights
                .get(name)
                .ok_or_else(|| Error(format!("missing tensor: {name}")))?;
            if tensor.shape != shape || tensor.data.len() != checked_product(&shape)? {
                return Err(Error(format!(
                    "incorrect shape/data length for tensor: {name}"
                )));
            }
            if tensor.data.iter().any(|x| !x.is_finite()) {
                return Err(Error(format!("nonfinite float32 value in tensor: {name}")));
            }
        }
        Ok(Self {
            config: checkpoint.config,
            weights: checkpoint.weights,
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error(format!("cannot open checkpoint: {e}")))?;
        let checkpoint = serde_json::from_reader(BufReader::new(file))
            .map_err(|e| Error(format!("invalid checkpoint JSON: {e}")))?;
        Self::from_checkpoint(checkpoint)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn new_state(&self) -> State {
        let d = self.config.hidden_dim;
        let w = self.config.window_size;
        State {
            hidden: vec![0.0; d],
            keys: vec![0.0; w * d],
            values: vec![0.0; w * d],
            window_size: w,
            filled: 0,
            next: 0,
        }
    }

    fn weight(&self, name: &str) -> &[f32] {
        &self.weights[name].data
    }

    pub fn step(&self, token: usize, state: &mut State) -> Result<Vec<f32>> {
        self.step_with_steps(token, state, self.config.recurrent_steps)
    }

    /// Consume one token, then return logits for the next token.
    ///
    /// A finite-input numerical overflow returns an error. Reset the state before
    /// reuse after such an error, since the current token's cache was appended.
    pub fn step_with_steps(
        &self,
        token: usize,
        state: &mut State,
        steps: usize,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let (d, e, w) = (c.hidden_dim, c.embedding_dim, c.window_size);
        if token >= c.vocab_size {
            return Err(Error(format!(
                "token {token} is outside vocabulary size {}",
                c.vocab_size
            )));
        }
        if steps == 0 {
            return Err(Error("recurrent_steps must be positive".into()));
        }
        if state.hidden.len() != d || state.window_size != w {
            return Err(Error("state dimensions do not match model".into()));
        }

        let embedding = &self.weight("embedding")[token * e..(token + 1) * e];
        let x = matvec(embedding, self.weight("projection"), d);
        let q = matvec(&x, self.weight("query"), d);
        let k = matvec(&x, self.weight("key"), d);
        let v = matvec(&x, self.weight("value"), d);

        let offset = state.next * d;
        state.keys[offset..offset + d].copy_from_slice(&k);
        state.values[offset..offset + d].copy_from_slice(&v);
        state.next = (state.next + 1) % w;
        state.filled = (state.filled + 1).min(w);

        // Accumulate in chronological order, also when the ring wraps.
        let oldest = if state.filled == w { state.next } else { 0 };
        let scale = (d as f32).sqrt();
        let mut scores = Vec::with_capacity(state.filled);
        for t in 0..state.filled {
            let offset = ((oldest + t) % w) * d;
            scores.push(dot(&q, &state.keys[offset..offset + d]) / scale);
        }
        finite(&scores)?;
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for score in &mut scores {
            *score = (*score - max_score).exp();
            sum += *score;
        }
        let mut attention = vec![0.0; d];
        for (t, score) in scores.iter().enumerate() {
            let offset = ((oldest + t) % w) * d;
            for j in 0..d {
                attention[j] += (score / sum) * state.values[offset + j];
            }
        }
        let u: Vec<f32> = x.iter().zip(attention).map(|(x, a)| x + a).collect();
        let gate_input = matvec(&u, self.weight("gate_input"), d);
        let candidate_input = matvec(&u, self.weight("candidate_input"), d);
        let mut h = state.hidden.clone();
        for _ in 0..steps {
            let gate_hidden = matvec(&h, self.weight("gate_hidden"), d);
            let candidate_hidden = matvec(&h, self.weight("candidate_hidden"), d);
            for j in 0..d {
                let gate = sigmoid(gate_input[j] + gate_hidden[j] + self.weight("gate_bias")[j]);
                let candidate =
                    (candidate_input[j] + candidate_hidden[j] + self.weight("candidate_bias")[j])
                        .tanh();
                h[j] = (1.0 - gate) * h[j] + gate * candidate;
            }
        }
        finite(&h)?;
        let mut projected = vec![0.0; e];
        for (j, value) in projected.iter_mut().enumerate() {
            *value = dot(&h, &self.weight("projection")[j * d..(j + 1) * d]);
        }
        let mut logits = self.weight("output_bias").to_vec();
        for (i, logit) in logits.iter_mut().enumerate() {
            *logit += dot(&projected, &self.weight("embedding")[i * e..(i + 1) * e]);
        }
        finite(&logits)?;
        state.hidden.copy_from_slice(&h);
        Ok(logits)
    }
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error(
            "nonfinite inference result; check weight scale and reset state".into(),
        ))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn matvec(input: &[f32], matrix: &[f32], outputs: usize) -> Vec<f32> {
    let mut result = vec![0.0; outputs];
    for (i, x) in input.iter().enumerate() {
        for j in 0..outputs {
            result[j] += x * matrix[i * outputs + j];
        }
    }
    result
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exp = x.exp();
        exp / (1.0 + exp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint() -> Checkpoint {
        let config = Config {
            vocab_size: 2,
            embedding_dim: 1,
            hidden_dim: 1,
            window_size: 2,
            recurrent_steps: 1,
        };
        let weights = config
            .weight_shapes()
            .into_iter()
            .map(|(name, shape)| {
                let data = vec![0.0; checked_product(&shape).unwrap()];
                (name.into(), Tensor { shape, data })
            })
            .collect();
        let mut cp = Checkpoint {
            format: "elliot-m0-v1".into(),
            config,
            weights,
        };
        cp.weights.get_mut("embedding").unwrap().data = vec![1.0, 2.0];
        cp.weights.get_mut("projection").unwrap().data[0] = 1.0;
        cp.weights.get_mut("value").unwrap().data[0] = 1.0;
        cp.weights.get_mut("candidate_input").unwrap().data[0] = 1.0;
        cp
    }

    #[test]
    fn matches_hand_calculated_transition_and_window_eviction() {
        let model = Model::from_checkpoint(checkpoint()).unwrap();
        let mut state = model.new_state();
        let first = model.step(0, &mut state).unwrap();
        let h1 = 0.5 * 2.0f32.tanh();
        assert!((first[0] - h1).abs() < 1e-6);
        assert!((first[1] - 2.0 * h1).abs() < 1e-6);
        model.step(1, &mut state).unwrap();
        let h2 = 0.5 * h1 + 0.5 * 3.5f32.tanh();
        assert!((state.hidden()[0] - h2).abs() < 1e-6);
        model.step(1, &mut state).unwrap();
        let h3 = 0.5 * h2 + 0.5 * 4.0f32.tanh();
        assert!((state.hidden()[0] - h3).abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_checkpoint_schema_shape_and_values() {
        let mut cp = checkpoint();
        cp.format = "future".into();
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.config.window_size = 0;
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.weights.remove("query");
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.weights.insert(
            "extra".into(),
            Tensor {
                shape: vec![1],
                data: vec![0.0],
            },
        );
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.weights.get_mut("projection").unwrap().shape = vec![2, 1];
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.weights.get_mut("projection").unwrap().data.clear();
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.weights.get_mut("projection").unwrap().data[0] = f32::INFINITY;
        assert!(Model::from_checkpoint(cp).is_err());
        let mut cp = checkpoint();
        cp.config.hidden_dim = usize::MAX;
        assert!(Model::from_checkpoint(cp).is_err());
    }

    #[test]
    fn rejects_duplicate_json_object_keys() {
        let json = serde_json::to_string(&checkpoint()).unwrap();
        let duplicate_weight = json.replacen(
            "\"weights\":{",
            "\"weights\":{\"query\":{\"shape\":[1,1],\"data\":[0]},",
            1,
        );
        assert!(serde_json::from_str::<Checkpoint>(&duplicate_weight).is_err());
        let duplicate_config =
            json.replacen("\"vocab_size\":2", "\"vocab_size\":2,\"vocab_size\":2", 1);
        assert!(serde_json::from_str::<Checkpoint>(&duplicate_config).is_err());
        let duplicate_shape = json.replacen("\"shape\":[1]", "\"shape\":[1],\"shape\":[1]", 1);
        assert!(serde_json::from_str::<Checkpoint>(&duplicate_shape).is_err());
        let duplicate_format = json.replacen(
            "\"format\":\"elliot-m0-v1\"",
            "\"format\":\"elliot-m0-v1\",\"format\":\"elliot-m0-v1\"",
            1,
        );
        assert!(serde_json::from_str::<Checkpoint>(&duplicate_format).is_err());
    }

    #[test]
    fn bounded_state_depth_reset_and_session_independence() {
        let model = Model::from_checkpoint(checkpoint()).unwrap();
        let mut state = model.new_state();
        let expected = model.step(0, &mut model.new_state()).unwrap();
        let bytes = model.config().state_payload_bytes().unwrap();
        let params = model.config().parameter_count().unwrap();
        for t in 0..1000 {
            model.step_with_steps(t % 2, &mut state, 4).unwrap();
            assert_eq!(state.payload_bytes(), bytes);
            assert_eq!(state.keys.len(), 2);
            assert_eq!(state.values.len(), 2);
        }
        assert_eq!(model.config().parameter_count().unwrap(), params);
        let fresh = model.step(0, &mut model.new_state()).unwrap();
        assert_eq!(expected, fresh);
        state.reset();
        assert_eq!(expected, model.step(0, &mut state).unwrap());
        assert!(model.step(2, &mut state).is_err());
        assert!(model.step_with_steps(0, &mut state, 0).is_err());
    }
}
