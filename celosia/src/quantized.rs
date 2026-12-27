//! Weights stored as 8-bit integers, to keep the assets small. They become `f32` again on loading, so this
//! changes neither the speed nor the memory use.

use serde::{Deserialize, Serialize};

/// Rows of numbers from -127 to 127, each with the scale that gives back the values.
#[derive(Serialize, Deserialize)]
pub struct Quantized {
  scales: Vec<f32>,
  data: Vec<i8>,
}

impl Quantized {
  /// `row_len` is the length of the last dimension.
  pub fn new(values: &[f32], row_len: usize) -> Self {
    let mut scales = Vec::new();
    let mut data = Vec::with_capacity(values.len());
    for row in values.chunks(row_len) {
      let max = row.iter().fold(0f32, |max, x| max.max(x.abs()));
      // any scale will do for a row of zeros
      let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
      scales.push(scale);
      data.extend(row.iter().map(|x| (x / scale).round() as i8));
    }
    Self { scales, data }
  }

  pub fn to_f32(&self) -> Vec<f32> {
    let row_len = (self.data.len() / self.scales.len().max(1)).max(1);
    self
      .data
      .chunks(row_len)
      .zip(&self.scales)
      .flat_map(|(row, scale)| row.iter().map(move |x| f32::from(*x) * scale))
      .collect()
  }
}

/// For `#[serde(with = "...")]` on an `Array2<f32>`.
pub mod matrix {
  use super::Quantized;
  use ndarray::Array2;
  use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

  pub fn serialize<S: Serializer>(matrix: &Array2<f32>, serializer: S) -> Result<S::Ok, S::Error> {
    let values: Vec<f32> = matrix.iter().copied().collect();
    (matrix.dim(), Quantized::new(&values, matrix.ncols().max(1))).serialize(serializer)
  }

  pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Array2<f32>, D::Error> {
    let (dim, quantized) = <((usize, usize), Quantized)>::deserialize(deserializer)?;
    Array2::from_shape_vec(dim, quantized.to_f32()).map_err(D::Error::custom)
  }
}

#[cfg(test)]
mod tests {
  use super::Quantized;

  #[test]
  fn round_trip() {
    let values = [0.5, -1.0, 0.25, 0.0, 0.0, 0.0, 100.0, -3.0, 40.0];
    let restored = Quantized::new(&values, 3).to_f32();
    assert_eq!(restored.len(), values.len());
    for (row, (a, b)) in values
      .iter()
      .zip(&restored)
      .enumerate()
      .map(|(i, x)| (i / 3, x))
    {
      let max = [1.0f32, 0.0, 100.0][row];
      assert!((a - b).abs() <= max / 127.0 / 2.0 + 1e-6, "{a} became {b}");
    }
  }
}
