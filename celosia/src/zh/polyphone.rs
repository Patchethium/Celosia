//! Inference of [g2pS](https://huggingface.co/baicai1145/g2pS)-Pro, which tells the readings of
//! polyphones apart. It is a port of the NumPy runtime there (`runtime_pro.py`,
//! `compact_lexicon.py`), with the same results.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use ndarray::{concatenate, prelude::*};
use serde::{Deserialize, Serialize};

use super::constant::is_chinese;
use super::lexicon::{to_string, Lexicon};

/// The model as `pack` stores it.
#[derive(Serialize, Deserialize)]
pub struct PolyphoneData {
  /// The characters the model knows, with their ids.
  pub vocab: Vec<(char, u32)>,
  pub unk: u32,
  /// The readings, in numbered pinyin.
  pub labels: Vec<String>,
  /// The polyphones, and which of the labels they can have.
  pub polyphones: Vec<(char, Vec<u16>)>,
  pub tensors: Vec<(String, Tensor)>,
}

#[derive(Serialize, Deserialize)]
pub struct Tensor {
  pub shape: Vec<usize>,
  pub data: TensorData,
}

#[derive(Serialize, Deserialize)]
pub enum TensorData {
  /// The bits of half precision floats.
  F16(Vec<u16>),
  F32(Vec<f32>),
  Index(Vec<u16>),
}

// the hyperparameters, from the model's `config.json`
const N_HEADS: usize = 6;
const N_CONTEXT_BLOCKS: usize = 3;
const N_TARGET_BLOCKS: usize = 4;
/// How much the readings in the lexicon count.
const PRIOR_ALPHA: f32 = 0.25;
/// A reading this probable after half of the target blocks is final.
const EXIT_THRESHOLD: f32 = 0.9;

/// The longest text the model takes, in characters.
pub(crate) const MAX_LEN: usize = 128;
const MAX_WORD_LEN: usize = 6;
const MAX_SPANS: usize = 48;
const MAX_ITEMS: usize = 8;

const EPS: f32 = 1e-6;

/// A SwiGLU layer, with the scale of the norm before it folded in.
struct FeedForward {
  w1: Array2<f32>,
  w2: Array2<f32>,
  w3: Array2<f32>,
}

struct ContextBlock {
  qkv: Array2<f32>,
  out: Array2<f32>,
  lattice_bias: Array2<f32>,
  ff: FeedForward,
}

/// Differential attention from the polyphones to the text, over several streams.
struct TargetBlock {
  query: Array2<f32>,
  out: Array2<f32>,
  head_norm: Array1<f32>,
  lambda: Vec<f32>,
  attention_scale: f32,
  ff: FeedForward,
  mix_residual: Array2<f32>,
  mix_in: Array1<f32>,
  mix_out: Array1<f32>,
}

struct Linear {
  weight: Array2<f32>,
  bias: Array1<f32>,
}

/// Words of the lexicon as evidence for a reading.
struct LexiconAttention {
  span: Linear,
  length: Array2<f32>,
  role: Array2<f32>,
  tiling: Array2<f32>,
  key: Linear,
  value: Linear,
  key_norm: Array1<f32>,
  query_norm: Array1<f32>,
}

/// A small correction that depends on the register of the text.
struct Register {
  gate: (Linear, Linear),
  lora: [(Array2<f32>, Array2<f32>); 2],
  bias: Array2<f32>,
  lexicon_damp: f32,
}

pub(crate) struct PolyphoneModel {
  vocab: HashMap<char, u32>,
  unk: u32,
  labels: Vec<String>,
  label_ids: HashMap<String, usize>,
  polyphones: HashMap<char, (usize, Vec<u16>)>,

  emb: Array2<f32>,
  lattice_emb: Array2<f32>,
  stem: Vec<(Array2<f32>, Array1<f32>)>,
  stem_norm: Array1<f32>,
  context_blocks: Vec<ContextBlock>,
  key_value: Array2<f32>,
  label_phonology: Array2<f32>,
  lexicon: LexiconAttention,
  pos_hidden: Linear,
  pos_out: Linear,
  pos_emb: Array2<f32>,
  depth_norm: Array1<f32>,
  depth_query: Array1<f32>,
  target_blocks: Vec<TargetBlock>,
  mid_streams: Array1<f32>,
  mid_norm: Array1<f32>,
  final_streams: Array1<f32>,
  final_norm: Array1<f32>,
  readout: Array2<f32>,
  char_bias: Array2<f32>,
  register: Register,
}

/// A word of the lexicon in the text, from `start` to and with `end`.
struct Span {
  start: usize,
  end: usize,
  readings: Vec<Vec<usize>>,
}

/// A word that contains a polyphone, and the label it would give it.
struct Item {
  start: usize,
  end: usize,
  label: usize,
  /// Whether other words fit next to it, and how many overlap with it.
  tiling: [f32; 3],
}

struct Loader(HashMap<String, Tensor>);

impl Loader {
  fn take(&mut self, name: &str) -> Result<ArrayD<f32>> {
    let tensor = self
      .0
      .remove(name)
      .with_context(|| format!("no tensor {name}"))?;
    let data = match tensor.data {
      TensorData::F16(bits) => bits.into_iter().map(f16_to_f32).collect(),
      TensorData::F32(data) => data,
      TensorData::Index(data) => data.into_iter().map(f32::from).collect(),
    };
    Ok(ArrayD::from_shape_vec(tensor.shape, data)?)
  }

  fn vector(&mut self, name: &str) -> Result<Array1<f32>> {
    Ok(self.take(name)?.into_dimensionality()?)
  }

  fn matrix(&mut self, name: &str) -> Result<Array2<f32>> {
    Ok(self.take(name)?.into_dimensionality()?)
  }

  /// A PyTorch weight, transposed so that it can be multiplied from the right.
  fn weight(&mut self, name: &str) -> Result<Array2<f32>> {
    Ok(
      self
        .matrix(name)?
        .reversed_axes()
        .as_standard_layout()
        .into_owned(),
    )
  }

  fn linear(&mut self, name: &str) -> Result<Linear> {
    Ok(Linear {
      weight: self.weight(&format!("{name}.weight"))?,
      bias: self.vector(&format!("{name}.bias"))?,
    })
  }

  /// The product of two low-rank factors.
  fn product(&mut self, a: &str, b: &str) -> Result<Array2<f32>> {
    Ok(self.matrix(a)?.dot(&self.weight(b)?))
  }

  fn indices(&mut self, name: &str) -> Result<Vec<usize>> {
    match self.0.remove(name).map(|t| t.data) {
      Some(TensorData::Index(data)) => Ok(data.into_iter().map(usize::from).collect()),
      _ => anyhow::bail!("no index tensor {name}"),
    }
  }

  fn feed_forward(&mut self, prefix: &str) -> Result<FeedForward> {
    let norm = self.vector(&format!("{prefix}n2.w"))?.insert_axis(Axis(1));
    Ok(FeedForward {
      w1: self.weight(&format!("{prefix}ffn.w1.weight"))? * &norm,
      w2: self.weight(&format!("{prefix}ffn.w2.weight"))? * &norm,
      w3: self.weight(&format!("{prefix}ffn.w3.weight"))?,
    })
  }
}

impl PolyphoneModel {
  pub fn new(data: PolyphoneData) -> Result<Self> {
    let mut l = Loader(data.tensors.into_iter().collect());
    let context_blocks = (0..N_CONTEXT_BLOCKS)
      .map(|i| {
        let p = format!("ctx_blocks.{i}.");
        let norm = l.vector(&format!("{p}n1.w"))?.insert_axis(Axis(1));
        Ok(ContextBlock {
          qkv: l.weight(&format!("{p}qkv.weight"))? * &norm,
          out: l.weight(&format!("{p}o.weight"))?,
          lattice_bias: l.matrix(&format!("{p}lat_bias_w"))?,
          ff: l.feed_forward(&p)?,
        })
      })
      .collect::<Result<_>>()?;
    let target_blocks = (0..N_TARGET_BLOCKS)
      .map(|i| {
        let p = format!("tgt_blocks.{i}.");
        let norm = l.vector(&format!("{p}n1.w"))?.insert_axis(Axis(1));
        let lambda_init = (0.8 - 0.6 * (-0.3 * i as f64).exp()) as f32;
        let mut lambda_part = |n: usize| -> Result<Array1<f32>> {
          let q = l.matrix(&format!("{p}xattn.lam_q{n}"))?;
          let k = l.matrix(&format!("{p}xattn.lam_k{n}"))?;
          Ok((q * k).sum_axis(Axis(1)).exp())
        };
        let lambda = (lambda_part(1)? - lambda_part(2)? + lambda_init).to_vec();
        Ok(TargetBlock {
          query: l.weight(&format!("{p}xattn.q_proj.weight"))? * &norm,
          out: l.weight(&format!("{p}xattn.o_proj.weight"))?,
          head_norm: l.vector(&format!("{p}xattn.head_norm.w"))?,
          lambda,
          attention_scale: 1.0 - lambda_init,
          ff: l.feed_forward(&p)?,
          mix_residual: sinkhorn(l.matrix(&format!("{p}h_res_logits"))?),
          mix_in: softmax(l.vector(&format!("{p}h_pre_logits"))?),
          mix_out: l
            .vector(&format!("{p}h_post_logits"))?
            .mapv(|x| 2.0 * sigmoid(x)),
        })
      })
      .collect::<Result<_>>()?;

    let mut label_phonology = Array2::zeros((data.labels.len(), 0));
    for (table, index) in [("ini", "ini"), ("fin", "fin"), ("tone", "tone")] {
      let table = l.matrix(&format!("phon_enc.{table}_emb.weight"))?;
      let part = table.select(Axis(0), &l.indices(&format!("label_{index}"))?);
      label_phonology = if label_phonology.is_empty() {
        part
      } else {
        label_phonology + part
      };
    }
    rms_norm(&mut label_phonology);
    label_phonology *= &l.vector("phon_enc.norm.w")?;
    let readout =
      label_phonology.dot(&l.weight("phon_to_readout.weight")?) + l.matrix("readout_delta")?;

    let lora_a = l.take("reg_lora_a")?.into_dimensionality::<Ix3>()?;
    let lora_b = l.take("reg_lora_b")?.into_dimensionality::<Ix3>()?;
    let lora = [0, 1].map(|i| {
      let transposed = |a: &Array3<f32>| {
        let a = a.index_axis(Axis(0), i).reversed_axes();
        a.as_standard_layout().into_owned()
      };
      (transposed(&lora_a), transposed(&lora_b))
    });
    let register = Register {
      gate: (l.linear("reg_gate.0")?, l.linear("reg_gate.2")?),
      lora,
      bias: l.product("reg_bias_u.weight", "reg_bias_v")?,
      lexicon_damp: sigmoid(l.vector("reg_lex_damp")?[0]),
    };

    Ok(Self {
      emb: l.product("emb.weight", "emb_proj.weight")?,
      lattice_emb: l.weight("lat_char_proj.weight")?,
      stem: (0..3)
        .map(|i| {
          let weight = l.take(&format!("stem.convs.{i}.weight"))?;
          let weight = weight.into_dimensionality::<Ix3>()?;
          let bias = l.vector(&format!("stem.convs.{i}.bias"))?;
          Ok((weight.index_axis_move(Axis(1), 0).reversed_axes(), bias))
        })
        .collect::<Result<_>>()?,
      stem_norm: l.vector("stem.norm.w")?,
      context_blocks,
      key_value: l.weight("kv_proj.weight")? * &l.vector("kv_norm.w")?.insert_axis(Axis(1)),
      label_phonology,
      lexicon: LexiconAttention {
        span: l.linear("lexicon.span_proj")?,
        length: l.matrix("lexicon.len_emb")?,
        role: l.matrix("lexicon.role_emb")?,
        tiling: l.weight("lexicon.tiling_proj.weight")?,
        key: l.linear("lexicon.k_proj")?,
        value: l.linear("lexicon.v_proj")?,
        key_norm: l.vector("lexicon.norm_k.w")?,
        query_norm: l.vector("lexicon.norm_q.w")?,
      },
      pos_hidden: l.linear("pos_head.0")?,
      pos_out: l.linear("pos_head.3")?,
      pos_emb: l.product("pos_emb", "pos_proj.weight")?,
      depth_norm: l.vector("depth_attnres.norm.w")?,
      depth_query: l.vector("depth_attnres.q")?,
      target_blocks,
      mid_streams: softmax(l.vector("mid_stream_logits")?),
      mid_norm: l.vector("mid_norm.w")?,
      final_streams: softmax(l.vector("stream_readout_logits")?),
      final_norm: l.vector("n_final.w")?,
      readout,
      char_bias: l.product("char_bias.0.weight", "char_bias.1.weight")?,
      register,
      vocab: data.vocab.into_iter().collect(),
      unk: data.unk,
      label_ids: data.labels.iter().cloned().zip(0..).collect(),
      labels: data.labels,
      polyphones: data
        .polyphones
        .into_iter()
        .enumerate()
        .map(|(i, (c, labels))| (c, (i, labels)))
        .collect(),
    })
  }

  #[cfg(test)]
  pub fn labels(&self) -> impl Iterator<Item = &str> {
    self.labels.iter().map(String::as_str)
  }

  /// The readings of the polyphones in a text of up to [`MAX_LEN`] characters, with their
  /// positions.
  ///
  /// The model was trained on whole sentences, and needs the punctuation at the end.
  pub fn predict(&self, text: &[char], lexicon: &Lexicon) -> Vec<(usize, &str)> {
    assert!(text.len() <= MAX_LEN);
    let mut positions = Vec::new();
    let mut polyphones = Vec::new();
    for (i, c) in text.iter().enumerate() {
      if let Some((id, labels)) = self.polyphones.get(c) {
        positions.push(i);
        polyphones.push((*id, labels.as_slice()));
      }
    }
    if positions.is_empty() {
      return Vec::new();
    }
    let labels = self.forward(
      text,
      &positions,
      &polyphones,
      &self.find_spans(text, lexicon),
    );
    let readings = labels.into_iter().map(|l| self.labels[l].as_str());
    positions.into_iter().zip(readings).collect()
  }

  /// The words in the text, by start and end.
  fn find_spans(&self, text: &[char], lexicon: &Lexicon) -> Vec<Span> {
    let mut spans = Vec::new();
    for start in 0..text.len() {
      for end in start + 1..text.len().min(start + MAX_WORD_LEN) {
        if !is_chinese(text[end]) {
          break;
        }
        if let Some(readings) = lexicon.readings(&to_string(&text[start..=end])) {
          let label = |s: &str| self.label_ids.get(s).copied().unwrap_or(usize::MAX);
          spans.push(Span {
            start,
            end,
            readings: readings
              .map(|r| r.into_iter().map(label).collect())
              .collect(),
          });
        }
      }
    }
    spans
  }

  fn find_items(&self, text: &[char], position: usize, spans: &[Span]) -> Vec<Item> {
    let is_boundary = |i: usize| !is_chinese(text[i]) || text[i] == '〇';
    let mut items: Vec<Item> = Vec::new();
    let mut seen = HashSet::new();
    for span in spans {
      let (s, e) = (span.start, span.end);
      if !(s..=e).contains(&position) {
        continue;
      }
      let left = s == 0 || is_boundary(s - 1) || spans.iter().any(|o| o.end == s - 1);
      let right =
        e == text.len() - 1 || is_boundary(e + 1) || spans.iter().any(|o| o.start == e + 1);
      let conflicts = spans
        .iter()
        .filter(|o| {
          (o.start < s && s <= o.end && o.end < e) || (s < o.start && o.start <= e && e < o.end)
        })
        .count();
      let tiling = [
        left as u8 as f32,
        right as u8 as f32,
        conflicts.min(4) as f32 * 0.25,
      ];
      for reading in &span.readings {
        let label = reading[position - s];
        if label != usize::MAX && seen.insert((s, label)) {
          items.push(Item {
            start: s,
            end: e,
            label,
            tiling,
          });
        }
      }
    }
    // the ids are compared as strings, as in the original
    items.sort_by_cached_key(|i| {
      let fits = (i.tiling[0] + i.tiling[1]) as i32;
      let len = (i.end - i.start) as i32;
      (-fits, -len, i.start, i.label.to_string())
    });
    items.truncate(MAX_ITEMS);
    items
  }

  /// The label of each polyphone.
  fn forward(
    &self,
    text: &[char],
    positions: &[usize],
    polyphones: &[(usize, &[u16])],
    spans: &[Span],
  ) -> Vec<usize> {
    let len = text.len();
    let d = self.emb.ncols();
    let ids = text
      .iter()
      .map(|c| *self.vocab.get(c).unwrap_or(&self.unk) as usize)
      .collect::<Vec<_>>();
    let mut x =
      self.emb.select(Axis(0), &ids) + lattice_features(len, spans).dot(&self.lattice_emb);

    // three dilated depthwise convolutions of width 3
    let mut sum = x.clone();
    for (i, (weight, bias)) in self.stem.iter().enumerate() {
      let dilation = i + 1;
      sum += &(&x * &weight.row(1) + bias);
      if dilation < len {
        let mut after = sum.slice_mut(s![dilation.., ..]);
        after += &(&x.slice(s![..len - dilation, ..]) * &weight.row(0));
        let mut before = sum.slice_mut(s![..len - dilation, ..]);
        before += &(&x.slice(s![dilation.., ..]) * &weight.row(2));
      }
    }
    rms_norm(&mut sum);
    x = sum * &self.stem_norm;

    // the state of the polyphones after each block
    let mut depths = vec![x.select(Axis(0), positions)];
    let rope = Rope::new(d / N_HEADS);
    let all_positions = (0..len).collect::<Vec<_>>();
    let lattice = pair_lattice(len, spans);
    for block in &self.context_blocks {
      let qkv = normed(&x).dot(&block.qkv);
      let q = rope.rotate(heads(qkv.slice(s![.., ..d]), N_HEADS), &all_positions);
      let k = rope.rotate(heads(qkv.slice(s![.., d..2 * d]), N_HEADS), &all_positions);
      let v = heads(qkv.slice(s![.., 2 * d..]), N_HEADS);
      let outputs = (0..N_HEADS)
        .map(|h| {
          let mut scores = scores(&q[h], &k[h]);
          for (weight, channel) in block.lattice_bias.row(h).iter().zip(&lattice) {
            scores.scaled_add(*weight, channel);
          }
          softmax_rows(&mut scores);
          scores.dot(&v[h])
        })
        .collect::<Vec<_>>();
      x = &x + &join_heads(&outputs).dot(&block.out);
      x = &x + &block.ff.forward(&x);
      depths.push(x.select(Axis(0), positions));
    }

    let half_rope = Rope::new(d / N_HEADS / 2);
    let kv = normed(&x).dot(&self.key_value);
    let keys = half_rope.rotate(heads(kv.slice(s![.., ..d]), 2 * N_HEADS), &all_positions);
    let values = heads(kv.slice(s![.., d..]), N_HEADS);

    let h = depths.last().unwrap().clone();
    let items = positions
      .iter()
      .map(|p| self.find_items(text, *p, spans))
      .collect::<Vec<_>>();
    let (lexicon_vec, lexicon_prior) = self.lexicon_evidence(&h, &x, positions, &items);

    let mut pos = silu(self.pos_hidden.forward(&h));
    pos = self.pos_out.forward(&pos);
    softmax_rows(&mut pos);
    let pos_vec = pos.dot(&self.pos_emb);

    let depth_scores = depths.iter().map(|state| {
      let scores = (normed(state) * &self.depth_norm).dot(&self.depth_query);
      (scores / (d as f32).sqrt()).insert_axis(Axis(1))
    });
    let depth_scores = depth_scores.collect::<Vec<_>>();
    let views = depth_scores.iter().map(|s| s.view()).collect::<Vec<_>>();
    let mut depth_weights = concatenate(Axis(1), &views).unwrap();
    softmax_rows(&mut depth_weights);
    let mut depth_vec = Array2::zeros(h.raw_dim());
    for (state, weight) in depths.iter().zip(depth_weights.columns()) {
      depth_vec += &(state * &weight.insert_axis(Axis(1)));
    }

    let mut streams = vec![&h + &lexicon_vec, &h + &pos_vec, depth_vec];
    streams.insert(0, h);

    let candidate_scores = |state: ArrayView1<f32>, p: usize, bias: &dyn Fn(usize) -> f32| {
      let (id, labels) = polyphones[p];
      labels
        .iter()
        .map(|l| *l as usize)
        .map(|l| {
          (
            l,
            self.readout.row(l).dot(&state) + self.char_bias[[id, l]] + bias(l),
          )
        })
        .collect::<Vec<_>>()
    };

    let mut result = vec![None; positions.len()];
    for (i, block) in self.target_blocks.iter().enumerate() {
      let t = mix(&streams, &block.mix_in);
      let q = heads(normed(&t).dot(&block.query).view(), 2 * N_HEADS);
      let q = half_rope.rotate(q, positions);
      let outputs = (0..N_HEADS)
        .map(|h| {
          let attention = |i: usize| {
            let mut scores = scores(&q[2 * h + i], &keys[2 * h + i]);
            softmax_rows(&mut scores);
            scores
          };
          let mut out = (attention(0) - attention(1) * block.lambda[h]).dot(&values[h]);
          rms_norm(&mut out);
          out * &block.head_norm * block.attention_scale
        })
        .collect::<Vec<_>>();
      let attended = join_heads(&outputs).dot(&block.out);
      let update = block.ff.forward(&(&t + &attended)) + &attended;
      streams = (0..streams.len())
        .map(|s| mix(&streams, &block.mix_residual.row(s).to_owned()) + &update * block.mix_out[s])
        .collect();

      if i + 1 == N_TARGET_BLOCKS / 2 {
        let state = normed(&mix(&streams, &self.mid_streams)) * &self.mid_norm;
        for (p, result) in result.iter_mut().enumerate() {
          let prior = |l| lexicon_prior[p].as_ref().map_or(0.0, |prior| prior(l));
          let scores = candidate_scores(state.row(p), p, &prior);
          let (label, max) = argmax(&scores);
          let sum = scores.iter().map(|(_, s)| (s - max).exp()).sum::<f32>();
          *result = (1.0 / sum >= EXIT_THRESHOLD).then_some(label);
        }
        if result.iter().all(Option::is_some) {
          break;
        }
      }
    }

    if result.iter().any(Option::is_none) {
      let reg = &self.register;
      let mut state = normed(&mix(&streams, &self.final_streams)) * &self.final_norm;
      let mut gate = reg.gate.1.forward(&silu(reg.gate.0.forward(&state)));
      softmax_rows(&mut gate);
      let corrections = [0, 1].map(|i| {
        let (a, b) = &reg.lora[i];
        state.dot(a).dot(b) * gate.slice(s![.., i..i + 1])
      });
      for correction in &corrections {
        state += correction;
      }
      for (p, result) in result.iter_mut().enumerate() {
        let gate = gate[[p, 1]];
        let bias = |l| {
          let prior = lexicon_prior[p].as_ref().map_or(0.0, |prior| prior(l));
          gate * reg.bias[[polyphones[p].0, l]] + prior * (1.0 - gate * reg.lexicon_damp)
        };
        result.get_or_insert_with(|| argmax(&candidate_scores(state.row(p), p, &bias)).0);
      }
    }
    result.into_iter().map(Option::unwrap).collect()
  }

  /// What the words around each polyphone say: a vector, and the bias they give to a label.
  #[allow(clippy::type_complexity)]
  fn lexicon_evidence(
    &self,
    h: &Array2<f32>,
    context: &Array2<f32>,
    positions: &[usize],
    items: &[Vec<Item>],
  ) -> (Array2<f32>, Vec<Option<Box<dyn Fn(usize) -> f32>>>) {
    let lex = &self.lexicon;
    let d = h.ncols();
    let queries = normed(h) * &lex.query_norm;
    let mut vectors = Array2::zeros(h.raw_dim());
    let mut priors: Vec<Option<Box<dyn Fn(usize) -> f32>>> = Vec::with_capacity(items.len());
    for (p, items) in items.iter().enumerate() {
      if items.is_empty() {
        priors.push(None);
        continue;
      }
      let mut features = Array2::zeros((items.len(), lex.span.weight.nrows()));
      let mut extra = Array2::zeros((items.len(), d));
      for (i, item) in items.iter().enumerate() {
        let (start, end) = (context.row(item.start), context.row(item.end));
        let ends = (&start + &end) * 0.5;
        let mean = context
          .slice(s![item.start..=item.end, ..])
          .mean_axis(Axis(0))
          .unwrap();
        let mixed = (mean + &ends + (&start - &end).mapv(f32::abs) * 0.5) * 0.5;
        let mut row = features.row_mut(i);
        row.slice_mut(s![..d]).assign(&mixed);
        row.slice_mut(s![d..2 * d]).assign(&ends);
        row
          .slice_mut(s![2 * d..])
          .assign(&self.label_phonology.row(item.label));
        let role = match positions[p] {
          x if x == item.start => 0,
          x if x == item.end => 2,
          _ => 1,
        };
        let mut row = extra.row_mut(i);
        row += &lex.length.row((item.end - item.start - 1).min(4));
        row += &lex.role.row(role);
        row += &aview1(&item.tiling).dot(&lex.tiling);
      }
      let hidden = silu(lex.span.forward(&features)) + extra;
      let keys = normed(&lex.key.forward(&hidden)) * &lex.key_norm;
      let gates = (keys.dot(&queries.row(p)) / (d as f32).sqrt()).mapv(sigmoid);
      let sum = gates.sum();
      vectors
        .row_mut(p)
        .assign(&(gates.dot(&lex.value.forward(&hidden)) / (1.0 + sum)));
      let mut prior = HashMap::new();
      for (item, gate) in items.iter().zip(&gates) {
        *prior.entry(item.label).or_insert(0.0) += gate / (sum + 1e-6);
      }
      priors.push(Some(Box::new(move |label| {
        PRIOR_ALPHA * (prior.get(&label).unwrap_or(&0.0) + 1e-3f32).ln()
      })));
    }
    (vectors, priors)
  }
}

impl Linear {
  fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
    x.dot(&self.weight) + &self.bias
  }
}

impl FeedForward {
  fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
    let x = normed(x);
    (silu(x.dot(&self.w1)) * x.dot(&self.w2)).dot(&self.w3)
  }
}

/// Rotary position embeddings.
struct Rope {
  frequencies: Vec<f64>,
}

impl Rope {
  fn new(dim: usize) -> Self {
    let frequency = |i: usize| 1.0 / 10000f64.powf(2.0 * i as f64 / dim as f64);
    Self {
      frequencies: (0..dim / 2).map(frequency).collect(),
    }
  }

  fn rotate(&self, mut heads: Vec<Array2<f32>>, positions: &[usize]) -> Vec<Array2<f32>> {
    for (row, position) in positions.iter().enumerate() {
      for (i, frequency) in self.frequencies.iter().enumerate() {
        let (sin, cos) = (*position as f64 * frequency).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        for head in &mut heads {
          let (a, b) = (head[[row, 2 * i]], head[[row, 2 * i + 1]]);
          head[[row, 2 * i]] = a * cos - b * sin;
          head[[row, 2 * i + 1]] = a * sin + b * cos;
        }
      }
    }
    heads
  }
}

/// Per character: whether a word starts here, ends here or goes on, and the longest one's length.
fn lattice_features(len: usize, spans: &[Span]) -> Array2<f32> {
  let mut features = Array2::<f32>::zeros((len, 4));
  for span in spans {
    let word_len = (span.end - span.start + 1) as f32 / MAX_WORD_LEN as f32;
    features[[span.start, 0]] = 1.0;
    features[[span.end, 1]] = 1.0;
    for i in span.start..=span.end {
      if i != span.start && i != span.end {
        features[[i, 2]] = 1.0;
      }
      features[[i, 3]] = features[[i, 3]].max(word_len);
    }
  }
  features
}

/// Per pair of characters: whether they are in a word together, whether they are its two ends, and
/// whether they are in a word with other words next to it.
fn pair_lattice(len: usize, spans: &[Span]) -> [Array2<f32>; 3] {
  let mut spans = spans.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>();
  if spans.len() > MAX_SPANS {
    spans.sort_by_key(|(s, e)| (len - (e - s), *s));
    spans.truncate(MAX_SPANS);
  }
  let [mut same, mut ends, mut tiled] = [(); 3].map(|_| Array2::<f32>::zeros((len, len)));
  for (s, e) in &spans {
    let (s, e) = (*s, *e);
    same.slice_mut(s![s..=e, s..=e]).fill(1.0);
    ends[[s, e]] = 1.0;
    ends[[e, s]] = 1.0;
    let left = s == 0 || spans.iter().any(|o| o.1 == s - 1);
    let right = e == len - 1 || spans.iter().any(|o| o.0 == e + 1);
    let mut block = tiled.slice_mut(s![s..=e, s..=e]);
    block += 0.5 * (left as u8 + right as u8) as f32;
  }
  tiled.mapv_inplace(|x| x.min(1.0));
  [same, ends, tiled]
}

fn heads(x: ArrayView2<f32>, n: usize) -> Vec<Array2<f32>> {
  let dim = x.ncols() / n;
  (0..n)
    .map(|h| x.slice(s![.., h * dim..(h + 1) * dim]).to_owned())
    .collect()
}

fn join_heads(heads: &[Array2<f32>]) -> Array2<f32> {
  let views = heads.iter().map(|h| h.view()).collect::<Vec<_>>();
  concatenate(Axis(1), &views).unwrap()
}

fn scores(q: &Array2<f32>, k: &Array2<f32>) -> Array2<f32> {
  q.dot(&k.t()) / (q.ncols() as f32).sqrt()
}

/// The weighted sum of the streams.
fn mix(streams: &[Array2<f32>], weights: &Array1<f32>) -> Array2<f32> {
  let mut sum = Array2::zeros(streams[0].raw_dim());
  for (stream, weight) in streams.iter().zip(weights) {
    sum.scaled_add(*weight, stream);
  }
  sum
}

/// Ties go to the smaller label, as in NumPy.
fn argmax(scores: &[(usize, f32)]) -> (usize, f32) {
  let better = |a: (usize, f32), b: &(usize, f32)| {
    if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
      *b
    } else {
      a
    }
  };
  scores.iter().fold((usize::MAX, f32::NEG_INFINITY), better)
}

fn rms_norm(x: &mut Array2<f32>) {
  for mut row in x.rows_mut() {
    let mean_square = row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32;
    row *= 1.0 / (mean_square + EPS).sqrt();
  }
}

fn normed(x: &Array2<f32>) -> Array2<f32> {
  let mut x = x.clone();
  rms_norm(&mut x);
  x
}

fn silu(x: Array2<f32>) -> Array2<f32> {
  x.mapv_into(|x| x / (1.0 + (-x).min(20.0).exp()))
}

fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn softmax(x: Array1<f32>) -> Array1<f32> {
  let mut x = x.insert_axis(Axis(0));
  softmax_rows(&mut x);
  x.index_axis_move(Axis(0), 0)
}

fn softmax_rows(x: &mut Array2<f32>) {
  for mut row in x.rows_mut() {
    let max = row.fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    row.mapv_inplace(|x| (x - max).exp());
    let sum = row.sum();
    row /= sum;
  }
}

/// Makes the rows and the columns sum up to one.
fn sinkhorn(logits: Array2<f32>) -> Array2<f32> {
  let mut x = logits.mapv(|x| f64::from(x).exp());
  for _ in 0..10 {
    for axis in [Axis(1), Axis(0)] {
      let sum = x.sum_axis(axis).insert_axis(axis);
      x /= &sum;
    }
  }
  x.mapv(|x| x as f32)
}

fn f16_to_f32(bits: u16) -> f32 {
  let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
  let exponent = i32::from(bits >> 10 & 0x1f);
  let fraction = f32::from(bits & 0x3ff) / 1024.0;
  match exponent {
    0 => sign * fraction * 2f32.powi(-14),
    31 => f32::NAN,
    _ => sign * (1.0 + fraction) * 2f32.powi(exponent - 15),
  }
}
