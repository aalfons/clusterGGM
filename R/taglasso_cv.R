
# Function to evaluate tag-lasso on cross-validation folds
evaluate_taglasso <- function(X, A, lambda_cluster, lambda_sparsity, folds,
                              ...) {

  # compute score in hold-out samples
  scores <- sapply(folds, function(i) {

    # split data into estimation and hold-out sample
    X_estimation <- X[-i, , drop = FALSE]
    X_holdout <- X[i, , drop = FALSE]

    # compute covariance matrices on estimation and hold-out sample
    S_estimation <- cov(X_estimation)
    S_holdout <- cov(X_holdout)

    # fit method on the estimation sample
    # FIXME: sparsity weights need to be recomputed here
    fit <- taglasso(S_estimation, A, lambda_cluster = lambda_cluster,
                    lambda_sparsity = lambda_sparsity, ...)

    # compute score on hold-out sample
    .neg_log_likelihood(S_holdout, get_precision(fit))

  })

  # compute weighted average of scores on hold-out samples
  fold_weights <- sapply(folds, length)
  fold_weights <- fold_weights / sum(fold_weights)
  crossprod(fold_weights, scores)

}


## Function to select the optimal tuning parameters for taglasso
#' Cross-Validation for the Tree-Aggregated Graphical Lasso
#'
#' Perform cross-validation to tune the aggregation parameter
#' \code{lambda_cluster} and the sparsity parameter \code{lambda_sparsity} of
#' the tree-aggregated graphical lasso (tag-lasso) estimator of the precision
#' matrix. The scoring metric is the negative log-likelihood (lower is better).
#'
#' @inheritParams taglasso
#' @param lambda_cluster  a numeric vector of candidate values for the
#' aggregation parameter.
#' @param lambda_sparsity a numeric vector of candidate values for the
#' sparsity parameter.
#' @param folds  a list of indices giving the blocks of observations to be
#' folded into training and test data during cross-validation, as returned by
#' \code{\link{cv_folds}()}.
#' @param \dots additional arguments to be passed down to
#' \code{\link{taglasso}()}.
#'
#' @return A list with the following components:
#' \item{scores}{A data frame containing the values of the tuning parameters
#' and the corresponding cross-validation scores.}
#' \item{lambda_cluster_opt}{The optimal value of the aggregation parameter.}
#' \item{lambda_sparsity_opt}{The optimal value of the sparsity parameter.}
#' \item{score_opt}{The cross-validation score of the optimal combination of
#' tuning parameters.}
#'
#' @note The function interface and output structure are still experimental and
#' may change in the next version.
#'
#' @author Andreas Alfons
#'
#' @references
#' I. Wilms and J. Bien (2022) Tree-based Node Aggregation in Sparse Graphical
#' Models. \emph{Journal of Machine Learning Research}, \bold{23}(243), 1--36.
#' https://jmlr.org/papers/v23/21-0105.html
#'
#' @seealso \code{\link{taglasso}()}
#'
#' @examples
#' # Generate data
#' set.seed(3)
#' Theta <- matrix(
#'   c( 1.5, -0.5, -0.5,    0,    0,
#'     -0.5,  1.5, -0.5,    0,    0,
#'     -0.5, -0.5,  1.5,    0,    0,
#'      0  ,  0  ,  0  ,  4/3, -2/3,
#'      0,    0,    0,   -2/3,  4/3),
#'   nrow = 5, ncol = 5
#' )
#' X <- mvtnorm::rmvnorm(n = 100, sigma = solve(Theta))
#'
#' # Realistic tree structure that contains the true solution
#' A <- cbind(
#'   diag(5), c(0, 1, 1, 0, 0), c(0, 0, 0, 1, 1),
#'   c(1, 1, 1, 0, 0), rep(1, 5)
#' )
#'
#' # Perform cross-validation
#' fit_cv <- cv_taglasso(X, A, lambda_cluster = seq(0, 0.3, by = 0.1),
#'                       lambda_sparsity = seq(0, 0.3, by = 0.1),
#'                       folds = cv_folds(nrow(X), 5))
#'
#' # Estimate the precision matrix for fixed values of the
#' # aggregation and sparsity parameters
#' fit <- taglasso(X, A, lambda_cluster = fit_cv$lambda_cluster_opt,
#'                 lambda_sparsity = fit_cv$lambda_sparsity_opt)
#'
#' # Extract precision matrix and cluster membership
#' round(get_precision(fit), digits = 3)
#' get_clusters(fit)
#'
#' @export
cv_taglasso <- function(X, A, lambda_cluster, lambda_sparsity, folds, ...) {

  # define grid of hyperparameters
  grid <- expand.grid(lambda_cluster = lambda_cluster,
                      lambda_sparsity = lambda_sparsity)

  # compute scores
  scores <- mapply(function(lambda_cluster, lambda_sparsity, ...) {
    evaluate_taglasso(X, A, lambda_cluster = lambda_cluster,
                      lambda_sparsity = lambda_sparsity,
                      folds = folds, ...)
  }, lambda_cluster = grid$lambda_cluster,
  lambda_sparsity = grid$lambda_sparsity, ...)

  # Select best performing hyperparameters
  select <- which.min(scores)
  lambda_cluster_opt <- grid[select, 1]
  lambda_sparsity_opt <- grid[select, 2]

  # Return list of best performing hyperparameters
  list(scores = cbind(grid, score = scores), lambda_cluster_opt = lambda_cluster_opt,
       lambda_sparsity_opt = lambda_sparsity_opt, score_opt = scores[select])

}
