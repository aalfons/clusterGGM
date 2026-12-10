#' Weight Matrix for the Sparsity Penalty
#'
#' Obtain the weight matrix for the sparsity penalty in the clusterpath
#' estimator of the Gaussian graphical model (CGGM) or the tree-aggregated
#' graphical lasso (tag-lasso) estimator.
#'
#' In case the supplied matrix \code{S} is not invertible, adaptive weights
#' (\code{adaptive = TRUE}) are based on the inverse of \code{S + I}, where
#' \code{I} denotes the identity matrix.
#'
#' @param S  Numeric and symmetric matrix; the sample covariance matrix of the
#' data when estimating the precision matrix with \code{\link{cggm}()} or
#' \code{\link{taglasso}()}, or the sample precision matrix when estimating
#' the covariance matrix with \code{\link{cggm_cov}()}. Adaptive weights are
#' based on the inverse of \code{S}, so the same matrix should be passed here
#' as to the estimator.
#' @param adaptive  A logical indicating whether to use adaptive weights based
#' on the inverse of \code{S} (\code{TRUE}, the default) or unit weights equal
#' to 1 (\code{FALSE}).
#' @param power  Numeric; the power to be used in case of adaptive weights
#' (\code{adaptive = TRUE}).
#' @param max_weight  Numeric; the maximum weight to be used in case of
#' adaptive weights (\code{adaptive = TRUE}). This improves numerical
#' stability if some elements in the inverse of \code{S} are small in
#' magnitude. Note that the maximum weight is set before rescaling the
#' weights (if \code{scale_to_unit = TRUE}).
#' @param diagonal  A logical indicating whether to calculate the weights in
#' the diagonal so that diagonal elements are included in the sparsity penalty
#' (\code{TRUE}), or whether to set the weights in the diagonal to 0 in order
#' to exclude the diagonal elements from the sparsity penalty (\code{FALSE},
#' the default).
#' @param scale_to_unit  A logical indicating whether to rescale adaptive
#' weights (\code{adaptive = TRUE}) so that their sum is equal to the sum
#' of unit weights.
#' @param unit  A logical indicating whether to use unit weights equal to
#' one (\code{TRUE}) or adaptive weights based on the inverse of \code{S}
#' (\code{FALSE}, the default).
#'
#' @return A weight matrix for the sparsity penalty.
#'
#' @author Daniel J.W. Touw and Andreas Alfons
#'
#' @references
#' D.J.W. Touw, A. Alfons, P.J.F. Groenen and I. Wilms (2026) Clusterpath
#' Gaussian Graphical Modeling. \emph{Journal of Computational and Graphical
#' Statistics}. doi:10.1080/10618600.2026.2653764.
#'
#' I. Wilms and J. Bien (2022) Tree-based Node Aggregation in Sparse Graphical
#' Models. \emph{Journal of Machine Learning Research}, \bold{23}(243), 1--36.
#' https://jmlr.org/papers/v23/21-0105.html
#'
#' @seealso
#' \code{\link{cggm}()}, \code{\link{cggm_cv}()},
#' \code{\link{taglasso}()}, \code{\link{taglasso_cv}()}
#'
#' \code{\link{clusterpath_weights}()}
#'
#' @example inst/doc/examples/example-sparsity_weights.R
#'
#' @export

sparsity_weights <- function(S, adaptive = TRUE, power = 1, max_weight = 200,
                             diagonal = FALSE, scale_to_unit = TRUE) {

  # Initial estimate of precision matrix
  Theta <- .initial_Theta(S)
  p <- nrow(Theta)

  # Compute weights
  if (adaptive) {
    weights <- pmin((1 / abs(Theta))^power, max_weight)
  } else {
    weights <- matrix(1, nrow = p, ncol = p)
  }

  # If requested, set diagonal to zero
  if (!diagonal) diag(weights) <- 0

  # If requested, esure the weights sum up to what unit weights would sum up to
  if (scale_to_unit) {
    sum_unit_weights <- if (diagonal) p^2 else p * (p - 1)
    weights <- sum_unit_weights * weights / sum(weights)
  }

  # Return weights
  weights

}

#' @rdname sparsity_weights
#' @export
lasso_weights <- function(S, unit = FALSE)
{
    # Give warning that function is deprecated
    .Deprecated("sparsity_weights")

    # Initial estimate for Theta
    Theta = .initial_Theta(S)

    # Compute weights
    if (!unit) {
        weights = 1 / matrix(sapply(abs(Theta), max, 5e-3), nrow = nrow(Theta))
    } else {
        weights = matrix(1, nrow = nrow(Theta), ncol = ncol(Theta))
    }

    # Set diagonal to zero
    weights = weights - diag(diag(weights))

    # Make sure the weights sum to what unit weights would sum up to
    weights = weights / sum(weights) * nrow(weights) * (nrow(weights) - 1)

    return(weights)
}
