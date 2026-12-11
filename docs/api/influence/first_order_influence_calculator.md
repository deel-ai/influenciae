# First Order Influence Calculator

<sub>
    <img src="https://upload.wikimedia.org/wikipedia/commons/9/91/Octicons-mark-github.svg" width="20">
</sub>[View source](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/influence/first_order_influence_calculator.py) |
📰 [Original Paper](https://arxiv.org/abs/1703.04730) |
📰 [Paper Groups](https://arxiv.org/abs/1905.13289) |
📰 [Paper RelatIF](https://arxiv.org/abs/2003.11630) |

This method is an implementation of the famous technique introduced by Koh & Liang in 2017. 
In essence, by performing a first-order taylor approximation, it proposes that the influence 
function of a neural network model can be computed as follows:

$$ \mathcal{I} (z) \approx H_{\hat{\theta}}^{-1} \, \nabla_\theta \ell (\hat{\theta}, z), $$

where $H_{\hat{\theta}}^{-1}$ is the inverse of the mean hessian of the loss wrt the model's parameters
over the whole dataset, $\ell$ is the loss function with which the model was trained and $z$, a point
we wish to leave out of the training dataset.

In particular, this computation is carried out by the `InverseHessianVectorProduct` class, which allows
to do it in different ways, with each implementation having its pros and cons.

It can be used to compute the self-influence of individual and groups of points, and the influence of
training points (or groups) on other test points (or groups).

It also implements the RelatIF technique, which can be computed by setting the `normalize` attribute
to `True`.

PyTorch losses, gradients and Jacobians align sample weights from the leading batch axis. Scalar,
per-example, and shared leading-singleton weights are supported. Weights must
broadcast into the unreduced loss shape without expanding it.

## K-FAC

Select `ihvp_calculator="kfac"` or pass `KfacIHVPFactory(damping=...)` to
approximate curvature with an empirical Fisher block for each watched
`Dense`/`Linear` and standard `Conv2D`/`Conv2d` layer. Other watched parameters
contribute zero. Grouped and depthwise convolutions, Conv1d, and recurrent layers
are outside this approximation. Keras convolutions must use channels-last data.

Access watched kernels and biases through their affine layer, not directly in
the forward pass. Overridden affine calls are unsupported. Repeated calls to
the same layer are supported.

Use eager Keras calls for fitting and evaluation mode for stateful models during
scoring. Fitting uses evaluation behavior and restores the caller's model state.
The fit accepts float32 and float64. `target_layers` selects indices in
`layer_collection="top_level"` (default) or `"recursive"` traversal.
`module_partition_size` bounds capture to a subset of layers at the cost of
replaying the dataset. With damping set to zero, `singular_block_policy` controls
whether unresolved directions are projected to zero (`"zero"`) or raise (`"raise"`).
K-FAC is available for first-order scoring.

## EK-FAC

Select `ihvp_calculator="ekfac"` or use `EkfacIHVPFactory`. EK-FAC fits the same
Kronecker eigenbasis and then replays a re-iterable dataset to estimate the
mean squared per-example gradient in that basis. Repeated calls and positions
contribute to each example before squaring. `n_ekfac_samples` optionally limits
this pass to a prefix. Raw activation and derivative covariance matrices are
released after constructing the inverse.

The default is `damping_mode="scalar"` with `damping=1e-4`. With
`damping_mode="relative"`, the default is `0.1` times the mean corrected
eigenvalue of each block. A zero-curvature block under relative damping follows
`singular_block_policy`.

## Fisher estimates and sample weights

The default `fisher_type="empirical"` differentiates the weighted loss on
observed targets and excludes positions with zero weight from activation
averages. `fisher_type="true"` draws a target from the predictive distribution
and differentiates its negative log likelihood. It supports unit-variance
Gaussian (MSE), categorical cross entropy, and Bernoulli binary cross entropy,
with logits or probabilities as configured by the loss. Loss options such as
class weights and label smoothing are unsupported.

The sampled score scales by the square root of the weight, so its second
moment is linear in the weight. Activation averages also use linear weights in
this mode. Weights must be finite and non-negative. Both modes use position
weights for activation statistics only when their axes match the invocation.
Seed with `torch.manual_seed` or `tf.random.set_seed` for reproducible sampling
under a fixed dataset and layer partition order.

## Factor checkpoints

Set `factors_path` to write the fitted factors to a v4 checkpoint directory.
When the directory already contains a compatible checkpoint, the IHVP can
load it without accessing `train_dataset`; the dataset may be `None`. Damping
and singular handling are applied after loading, so one checkpoint supports
multiple damping settings.

Compatibility checks cover watched layout, Fisher options, and each required
tensor. They do not compare model parameter values, custom loss code, or data
identity. Use `overwrite_factors=True` to recompute a recognized checkpoint.
Replacement is validated before publishing and restores the previous checkpoint
if publication fails. Unrelated files are never replaced.

For dense query-side scoring and ranking, see [Query batching](query_batching.md).

## Notebooks

- [**Getting started**](https://drive.google.com/file/d/145Gi4gCYTKlRVJjsty5cPkdMGNJoNDws/view?usp=share_link)
- [**Using the first order influence calculator**](https://colab.research.google.com/drive/1WlYcQNu5obhVjhonN2QYi8ybKyZJl4iY?usp=sharing)

{{deel.influenciae.influence.first_order_influence_calculator.FirstOrderInfluenceCalculator}}
