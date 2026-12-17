//! ONNX export of the somtum recognizer, matching `train/export_onnx.py`.
//!
//! The runtime contract is input `x` `(n, 3, 48, w)` and output `p`
//! `(n, t, C)` softmax probabilities, class 0 the CTC blank and the space last.
//! Like PyTorch's exporter in eval mode, batch norms are folded into the
//! preceding convolutions, so the graph is Conv/Relu/MaxPool/Reshape/Conv1d/
//! Transpose/MatMul/Add/Softmax with no BatchNormalization nodes. The graph is
//! fixed, so the protobuf is written by hand rather than through a binding.

use std::path::Path;

use anyhow::{Context, Result};
use burn::nn::BatchNorm;
use burn::prelude::*;

use crate::model::Crnn;

/// BatchNormConfig's default epsilon, which train/model.py uses.
const BN_EPS: f32 = 1e-5;

// --- protobuf wire format ---------------------------------------------------

fn varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn key(out: &mut Vec<u8>, field: u32, wire: u32) {
    varint(out, ((field << 3) | wire) as u64);
}

fn f_int(out: &mut Vec<u8>, field: u32, v: i64) {
    key(out, field, 0);
    varint(out, v as u64);
}

fn f_bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
    key(out, field, 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn f_str(out: &mut Vec<u8>, field: u32, s: &str) {
    f_bytes(out, field, s.as_bytes());
}

// --- ONNX messages ----------------------------------------------------------

const ATTR_INT: i64 = 2;
const ATTR_INTS: i64 = 7;

fn attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut a = Vec::new();
    f_str(&mut a, 1, name);
    f_int(&mut a, 3, v);
    f_int(&mut a, 20, ATTR_INT);
    a
}

fn attr_ints(name: &str, vs: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    f_str(&mut a, 1, name);
    for &v in vs {
        f_int(&mut a, 8, v);
    }
    f_int(&mut a, 20, ATTR_INTS);
    a
}

fn node(op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut b = Vec::new();
    for i in inputs {
        f_str(&mut b, 1, i);
    }
    for o in outputs {
        f_str(&mut b, 2, o);
    }
    f_str(&mut b, 3, name);
    f_str(&mut b, 4, op);
    for a in attrs {
        f_bytes(&mut b, 5, a);
    }
    b
}

fn raw_bytes(data: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw
}

/// TensorProto: FLOAT (1) with raw_data.
fn tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    for &d in dims {
        f_int(&mut b, 1, d);
    }
    f_int(&mut b, 2, 1);
    f_str(&mut b, 8, name);
    f_bytes(&mut b, 9, &raw_bytes(data));
    b
}

/// TensorProto: INT64 (7) with raw_data.
fn tensor_i64(name: &str, dims: &[i64], data: &[i64]) -> Vec<u8> {
    let mut b = Vec::new();
    for &d in dims {
        f_int(&mut b, 1, d);
    }
    f_int(&mut b, 2, 7);
    f_str(&mut b, 8, name);
    let mut raw = Vec::with_capacity(data.len() * 8);
    for v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    f_bytes(&mut b, 9, &raw);
    b
}

enum Dim {
    Fixed(i64),
    Named(&'static str),
}

/// ValueInfoProto with a FLOAT tensor type.
fn value_info(name: &str, dims: &[Dim]) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims {
        let mut dim = Vec::new();
        match d {
            Dim::Fixed(n) => f_int(&mut dim, 1, *n),
            Dim::Named(s) => f_str(&mut dim, 2, s),
        }
        f_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    f_int(&mut tensor_type, 1, 1); // elem_type FLOAT
    f_bytes(&mut tensor_type, 2, &shape);
    let mut ty = Vec::new();
    f_bytes(&mut ty, 1, &tensor_type);
    let mut vi = Vec::new();
    f_str(&mut vi, 1, name);
    f_bytes(&mut vi, 2, &ty);
    vi
}

// --- weights ----------------------------------------------------------------

fn host<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.clone()
        .into_data()
        .try_to_vec_as::<f32>()
        .expect("reading tensor to host")
}

/// Fold a batch norm into the conv that feeds it: weight scaled per output
/// channel by `gamma / sqrt(var + eps)`, bias `beta + (conv_bias - mean) * scale`.
/// The conv's own bias is zero for the 2d blocks (bias=False) and present for
/// the 1d layers.
fn fold(
    weight: Vec<f32>,
    conv_bias: Vec<f32>,
    per_out: usize,
    bn: &BatchNorm,
) -> (Vec<f32>, Vec<f32>) {
    let gamma = host(&bn.gamma.val());
    let beta = host(&bn.beta.val());
    let mean = host(&bn.running_mean.value());
    let var = host(&bn.running_var.value());
    let out_c = gamma.len();
    assert_eq!(
        weight.len(),
        out_c * per_out,
        "conv weight / batch norm mismatch"
    );
    assert_eq!(conv_bias.len(), out_c, "conv bias / batch norm mismatch");
    let mut w = weight;
    let mut bias = vec![0f32; out_c];
    for o in 0..out_c {
        let scale = gamma[o] / (var[o] + BN_EPS).sqrt();
        for v in &mut w[o * per_out..(o + 1) * per_out] {
            *v *= scale;
        }
        bias[o] = beta[o] + (conv_bias[o] - mean[o]) * scale;
    }
    (w, bias)
}

fn zeros(n: usize) -> Vec<f32> {
    vec![0f32; n]
}

struct Graph {
    nodes: Vec<Vec<u8>>,
    inits: Vec<Vec<u8>>,
}

impl Graph {
    /// Conv2d (3x3, pad 1, bias folded from the batch norm) -> Relu -> optional MaxPool.
    fn conv2d(
        &mut self,
        idx: usize,
        x: &str,
        weight: &Tensor<4>,
        bn: &BatchNorm,
        pool: Option<([i64; 2], [i64; 2])>,
    ) -> String {
        let [out_c, in_c, kh, kw] = weight.dims();
        let wname = format!("conv{idx}.weight");
        let bname = format!("conv{idx}.bias");
        let (w, bias) = fold(host(weight), zeros(out_c), in_c * kh * kw, bn);
        self.inits.push(tensor_f32(
            &wname,
            &[out_c as i64, in_c as i64, kh as i64, kw as i64],
            &w,
        ));
        self.inits.push(tensor_f32(&bname, &[out_c as i64], &bias));
        let y = format!("conv{idx}_out");
        let attrs = [
            attr_ints("dilations", &[1, 1]),
            attr_int("group", 1),
            attr_ints("kernel_shape", &[kh as i64, kw as i64]),
            attr_ints("pads", &[1, 1, 1, 1]),
            attr_ints("strides", &[1, 1]),
        ];
        self.nodes.push(node(
            "Conv",
            &format!("conv{idx}"),
            &[x, &wname, &bname],
            &[&y],
            &attrs,
        ));
        let r = format!("relu{idx}_out");
        self.nodes
            .push(node("Relu", &format!("relu{idx}"), &[&y], &[&r], &[]));
        match pool {
            None => r,
            Some((kernel, strides)) => {
                let p = format!("pool{idx}_out");
                let attrs = [
                    attr_ints("kernel_shape", &kernel),
                    attr_ints("strides", &strides),
                ];
                self.nodes
                    .push(node("MaxPool", &format!("pool{idx}"), &[&r], &[&p], &attrs));
                p
            }
        }
    }

    /// Conv1d (k 3, `dilation` padding, bias folded from the batch norm) -> Relu.
    fn conv1d(
        &mut self,
        idx: usize,
        x: &str,
        weight: &Tensor<3>,
        conv_bias: Option<&Tensor<1>>,
        bn: &BatchNorm,
        dilation: i64,
    ) -> String {
        let [out_c, in_c, k] = weight.dims();
        let wname = format!("seq{idx}.weight");
        let bname = format!("seq{idx}.bias");
        let conv_bias = match conv_bias {
            Some(b) => host(b),
            None => zeros(out_c),
        };
        let (w, bias) = fold(host(weight), conv_bias, in_c * k, bn);
        self.inits.push(tensor_f32(
            &wname,
            &[out_c as i64, in_c as i64, k as i64],
            &w,
        ));
        self.inits.push(tensor_f32(&bname, &[out_c as i64], &bias));
        let y = format!("seq{idx}_out");
        let attrs = [
            attr_ints("dilations", &[dilation]),
            attr_int("group", 1),
            attr_ints("kernel_shape", &[k as i64]),
            attr_ints("pads", &[dilation, dilation]),
            attr_ints("strides", &[1]),
        ];
        self.nodes.push(node(
            "Conv",
            &format!("seq{idx}"),
            &[x, &wname, &bname],
            &[&y],
            &attrs,
        ));
        let r = format!("seq{idx}_relu");
        self.nodes
            .push(node("Relu", &format!("seq{idx}_relu"), &[&y], &[&r], &[]));
        r
    }
}

/// Write `rec.onnx` for `model` (inference weights; `model.valid()`).
pub fn export(model: &Crnn, path: &Path) -> Result<()> {
    let mut g = Graph {
        nodes: Vec::new(),
        inits: Vec::new(),
    };

    let x = g.conv2d(
        1,
        "x",
        &model.conv1.weight.val(),
        &model.bn1,
        Some(([2, 2], [2, 2])),
    );
    let x = g.conv2d(
        2,
        &x,
        &model.conv2.weight.val(),
        &model.bn2,
        Some(([2, 2], [2, 2])),
    );
    let x = g.conv2d(
        3,
        &x,
        &model.conv3.weight.val(),
        &model.bn3,
        Some(([2, 2], [2, 2])),
    );
    let x = g.conv2d(
        4,
        &x,
        &model.conv4.weight.val(),
        &model.bn4,
        Some(([2, 1], [2, 1])),
    );

    // (N, 256, 3, W/8) -> (N, 768, W/8); 0 copies the batch dim, -1 infers W/8.
    let [_, seq_in, _] = model.seq1.weight.val().dims();
    g.inits
        .push(tensor_i64("reshape.shape", &[3], &[0, seq_in as i64, -1]));
    g.nodes.push(node(
        "Reshape",
        "reshape",
        &[&x, "reshape.shape"],
        &["reshape_out"],
        &[attr_int("allowzero", 0)],
    ));
    let x = "reshape_out".to_string();

    let x = g.conv1d(
        1,
        &x,
        &model.seq1.weight.val(),
        model.seq1.bias.as_ref().map(|b| b.val()).as_ref(),
        &model.sbn1,
        1,
    );
    let x = g.conv1d(
        2,
        &x,
        &model.seq2.weight.val(),
        model.seq2.bias.as_ref().map(|b| b.val()).as_ref(),
        &model.sbn2,
        2,
    );
    let x = g.conv1d(
        3,
        &x,
        &model.seq3.weight.val(),
        model.seq3.bias.as_ref().map(|b| b.val()).as_ref(),
        &model.sbn3,
        4,
    );

    // (N, C, W/8) -> (N, W/8, C), then the linear head and softmax.
    g.nodes.push(node(
        "Transpose",
        "transpose",
        &[&x],
        &["transpose_out"],
        &[attr_ints("perm", &[0, 2, 1])],
    ));
    let fc_w = host(&model.fc.weight.val()); // Burn stores [d_input, d_output], MatMul's B layout
    let [d_in, classes] = model.fc.weight.val().dims();
    g.inits.push(tensor_f32(
        "fc.weight",
        &[d_in as i64, classes as i64],
        &fc_w,
    ));
    let fc_b = match &model.fc.bias {
        Some(b) => host(&b.val()),
        None => vec![0f32; classes],
    };
    g.inits
        .push(tensor_f32("fc.bias", &[classes as i64], &fc_b));
    g.nodes.push(node(
        "MatMul",
        "fc_matmul",
        &["transpose_out", "fc.weight"],
        &["fc_matmul_out"],
        &[],
    ));
    g.nodes.push(node(
        "Add",
        "fc_add",
        &["fc_matmul_out", "fc.bias"],
        &["fc_add_out"],
        &[],
    ));
    g.nodes.push(node(
        "Softmax",
        "softmax",
        &["fc_add_out"],
        &["p"],
        &[attr_int("axis", -1)],
    ));

    // GraphProto
    let mut graph = Vec::new();
    for n in &g.nodes {
        f_bytes(&mut graph, 1, n);
    }
    f_str(&mut graph, 2, "somtum");
    for t in &g.inits {
        f_bytes(&mut graph, 5, t);
    }
    let input = value_info(
        "x",
        &[
            Dim::Named("n"),
            Dim::Fixed(3),
            Dim::Fixed(48),
            Dim::Named("w"),
        ],
    );
    let output = value_info(
        "p",
        &[Dim::Named("n"), Dim::Named("t"), Dim::Fixed(classes as i64)],
    );
    f_bytes(&mut graph, 11, &input);
    f_bytes(&mut graph, 12, &output);

    // ModelProto, opset 17 like export_onnx.py.
    let mut opset = Vec::new();
    f_int(&mut opset, 2, 17);
    let mut model = Vec::new();
    f_int(&mut model, 1, 8); // ir_version
    f_str(&mut model, 2, "somtum-train");
    f_bytes(&mut model, 7, &graph);
    f_bytes(&mut model, 8, &opset);

    std::fs::write(path, &model).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}
