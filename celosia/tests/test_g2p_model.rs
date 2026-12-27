use celosia::g2p::model::{Beta, Decoder, DecoderLayer, LayerNorm, Linear, FFN, MHSA};
use ndarray::{array, s, Array1, Array2, Array3};

const D: usize = 4;

fn zero_linear() -> Linear {
  Linear {
    weight: Array2::zeros((D, D)),
    bias: Array1::zeros(D),
  }
}

fn zero_mhsa() -> MHSA {
  MHSA::new(
    zero_linear(),
    zero_linear(),
    zero_linear(),
    zero_linear(),
    1,
  )
}

fn identity_ln() -> LayerNorm {
  LayerNorm {
    weight: Array1::ones(D),
    bias: Array1::zeros(D),
  }
}

/// The decoder layer is post-norm, as in `train/model.py`: nothing is added after the last
/// layer norm. With zeroed sublayers only the norms are left, so the output is the normalized input.
#[test]
fn test_decoder_layer_ends_with_layer_norm() {
  let layer = DecoderLayer {
    self_mhsa: zero_mhsa(),
    cross_mhsa: zero_mhsa(),
    ffn: FFN {
      linear1: zero_linear(),
      linear2: zero_linear(),
    },
    ln1: identity_ln(),
    ln2: identity_ln(),
    ln3: identity_ln(),
  };
  let x = array![[1.0f32, 2.0, 3.0, 4.0], [4.0, -2.0, 0.0, 6.0]];
  let beta = Array3::zeros((1, 2, 2));
  let out = layer.forward(x.view(), x.view(), beta.view(), beta.view());

  let mut expected = x;
  identity_ln().forward_inplace(&mut expected);
  for (o, e) in out.iter().zip(expected.iter()) {
    assert!((o - e).abs() < 1e-3, "{out:?} != {expected:?}");
  }
}

/// The decoder is trained with a causal mask, so a later token must not change earlier outputs.
#[test]
fn test_decoder_is_causal() {
  let identity = || Linear {
    weight: Array2::eye(D),
    bias: Array1::zeros(D),
  };
  let decoder = Decoder {
    layers: vec![DecoderLayer {
      self_mhsa: MHSA::new(identity(), identity(), identity(), identity(), 1),
      cross_mhsa: zero_mhsa(),
      ffn: FFN {
        linear1: zero_linear(),
        linear2: zero_linear(),
      },
      ln1: identity_ln(),
      ln2: identity_ln(),
      ln3: identity_ln(),
    }],
    beta1: Beta::new(Array2::zeros((5, 1))),
    beta2: Beta::new(Array2::zeros((5, 1))),
  };
  let enc = Array2::zeros((2, D));
  let x = array![
    [1.0f32, 2.0, 3.0, 4.0],
    [4.0, -2.0, 0.0, 6.0],
    [-3.0, 5.0, 1.0, 0.0]
  ];
  let full = decoder.forward(x.clone(), enc.view());
  let prefix = decoder.forward(x.slice(s![..2, ..]).to_owned(), enc.view());
  assert!(full.iter().all(|v| v.is_finite()));
  for (f, p) in full.slice(s![..2, ..]).iter().zip(prefix.iter()) {
    assert!((f - p).abs() < 1e-5, "{full:?} != {prefix:?}");
  }
}
