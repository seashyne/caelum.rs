//! The somtum recognizer, matching `train/model.py` layer for layer: four
//! conv2d blocks (3-64-128-256-256, batch norm, ReLU, max pool) with a final
//! height-only pool, three dilated conv1d layers over the width, and a linear
//! CTC head. Input is (N, 3, 48, W), output (T, N, C) logits.

use burn::nn::conv::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{
    BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig1d, PaddingConfig2d,
};
use burn::prelude::*;
use burn::tensor::activation::relu;

#[derive(Module, Debug)]
pub struct Crnn {
    pub(crate) conv1: Conv2d,
    pub(crate) bn1: BatchNorm,
    pub(crate) conv2: Conv2d,
    pub(crate) bn2: BatchNorm,
    pub(crate) conv3: Conv2d,
    pub(crate) bn3: BatchNorm,
    pub(crate) conv4: Conv2d,
    pub(crate) bn4: BatchNorm,
    pool: MaxPool2d,
    pool_h: MaxPool2d,
    pub(crate) seq1: Conv1d,
    pub(crate) sbn1: BatchNorm,
    pub(crate) seq2: Conv1d,
    pub(crate) sbn2: BatchNorm,
    pub(crate) seq3: Conv1d,
    pub(crate) sbn3: BatchNorm,
    pub(crate) fc: Linear,
}

impl Crnn {
    pub fn new(classes: usize, hidden: usize, device: &Device) -> Self {
        let mid = hidden * 2;
        let conv2d = |i: usize, o: usize| {
            Conv2dConfig::new([i, o], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device)
        };
        let conv1d = |i: usize, o: usize, dilation: usize| {
            Conv1dConfig::new(i, o, 3)
                .with_padding(PaddingConfig1d::Explicit(dilation, dilation))
                .with_dilation(dilation)
                .init(device)
        };
        let bn = |c: usize| BatchNormConfig::new(c).init(device);
        Self {
            conv1: conv2d(3, 64),
            bn1: bn(64),
            conv2: conv2d(64, 128),
            bn2: bn(128),
            conv3: conv2d(128, 256),
            bn3: bn(256),
            conv4: conv2d(256, 256),
            bn4: bn(256),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            pool_h: MaxPool2dConfig::new([2, 1]).with_strides([2, 1]).init(),
            seq1: conv1d(256 * 3, mid, 1),
            sbn1: bn(mid),
            seq2: conv1d(mid, mid, 2),
            sbn2: bn(mid),
            seq3: conv1d(mid, mid, 4),
            sbn3: bn(mid),
            fc: LinearConfig::new(mid, classes).init(device),
        }
    }

    /// The device the parameters live on; the inference copy reports the
    /// non-autodiff device.
    pub fn device(&self) -> Device {
        self.fc.weight.val().device()
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<3> {
        let x = relu(self.bn1.forward(self.conv1.forward(x)));
        let x = self.pool.forward(x);
        let x = relu(self.bn2.forward(self.conv2.forward(x)));
        let x = self.pool.forward(x);
        let x = relu(self.bn3.forward(self.conv3.forward(x)));
        let x = self.pool.forward(x);
        let x = relu(self.bn4.forward(self.conv4.forward(x)));
        let x = self.pool_h.forward(x);

        let [n, c, h, w] = x.dims();
        let x = x.reshape([n, c * h, w]);
        let x = relu(self.sbn1.forward(self.seq1.forward(x)));
        let x = relu(self.sbn2.forward(self.seq2.forward(x)));
        let x = relu(self.sbn3.forward(self.seq3.forward(x)));

        let x = x.swap_dims(1, 2); // (N, W, mid)
        let x = self.fc.forward(x); // (N, W, C)
        x.swap_dims(0, 1) // (W, N, C)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_match_the_python_model() {
        let device = Device::default();
        let model = Crnn::new(169, 256, &device);
        let x = Tensor::<4>::zeros([2, 3, 48, 512], &device);
        let y = model.forward(x);
        assert_eq!(y.dims(), [64, 2, 169]);
    }
}
