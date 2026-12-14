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

## Choosing a curvature approximation

`FirstOrderInfluenceCalculator` delegates $H_{\hat{\theta}}^{-1} v$ to an
`InverseHessianVectorProduct` calculator (`ihvp_calculator`). Choose an approximation based on the
number of watched parameters and how many samples you need to score:

| Method | Selector (`ihvp_calculator`) | Curvature model | Scaling trade-off | Query mode (`preconditioning_mode="query"`) |
| :--- | :--- | :--- | :--- | :--- |
| Exact | `"exact"`, `IHVPCalculator.Exact`, `ExactIHVPFactory` | Full Hessian pseudoinverse | $O(P^2)$ memory, $O(P^3)$ inversion; best for small parameter subsets | Supported (requires square, symmetric/nearly symmetric matrix if supplied) |
| CGD | `"cgd"`, `IHVPCalculator.Cgd`, `CGDIHVPFactory` | Iterative conjugate gradient on exact HVPs | Low memory; solves per batch (slow when scoring many points) | Not supported |
| LiSSA | `"lissa"`, `IHVPCalculator.Lissa`, `LissaIHVPFactory` | Iterative Neumann series on exact HVPs | Low memory; requires tuning `damping` and `scale`, solves per batch | Not supported |
| K-FAC | `"kfac"`, `IHVPCalculator.Kfac`, `KfacIHVPFactory` | Block-diagonal Kronecker Fisher on watched affine layers | One pass per layer partition; fast, reusable fixed inverse (with v4 checkpoints) | Supported (self-adjoint) |
| EK-FAC | `"ekfac"`, `IHVPCalculator.Ekfac`, `EkfacIHVPFactory` | K-FAC eigenbasis with per-example corrected spectrum | Adds one correction pass per partition; tighter diagonal spectrum than K-FAC | Supported (self-adjoint) |

Keep curvature selection and scoring direction distinct:

- **[K-FAC and EK-FAC](kfac.md)** change the curvature approximation $P \approx H_{\hat{\theta}}^{-1}$
  (factor fitting, empirical vs. true Fisher, damping, and reusable v4 checkpoints).
- **[Query Batching](query_batching.md)** changes *where* a fixed inverse $P$ is applied
  (`preconditioning_mode="query"`), preserving the mathematical score for that inverse while
  avoiding stored training influence vectors.

## Notebooks

- [**Getting started**](https://drive.google.com/file/d/145Gi4gCYTKlRVJjsty5cPkdMGNJoNDws/view?usp=share_link)
- [**Using the first order influence calculator**](https://colab.research.google.com/drive/1WlYcQNu5obhVjhonN2QYi8ybKyZJl4iY?usp=sharing)

{{deel.influenciae.influence.first_order_influence_calculator.FirstOrderInfluenceCalculator}}
