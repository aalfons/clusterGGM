
# Function to evaluate tag-lasso on cross-validation folds
evaluate_taglasso <- function(X, A, lambda_cluster, lambda_sparsity, folds,
                              fold_weights, estimates = "refit", ...) {

  # initializations
  refit <- "refit" %in% estimates

  # compute scores in hold-out samples
  scores <- lapply(folds, function(i) {

    # split data into estimation and hold-out sample
    X_estimation <- X[-i, , drop = FALSE]
    X_holdout <- X[i, , drop = FALSE]

    # compute covariance matrices on estimation and hold-out sample
    S_estimation <- cov(X_estimation)
    S_holdout <- cov(X_holdout)

    # fit method on the estimation sample
    # FIXME: sparsity weights need to be recomputed here
    fit <- taglasso(S_estimation, A, lambda_cluster = lambda_cluster,
                    lambda_sparsity = lambda_sparsity, refit = refit,
                    ...)

    # compute score on hold-out sample
    sapply(estimates, function(estimate) {
      .neg_log_likelihood(S_holdout, get_precision(fit, estimate = estimate))
    })

  })
  scores <- do.call(rbind, scores)

  # compute weighted average of scores on hold-out samples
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
#' # Define grid of tuning parameters
#' lambda_grid <- expand.grid(lambda_cluster = seq(0, 0.3, by = 0.1),
#'                            lambda_sparsity = seq(0, 0.3, by = 0.1))
#'
#' # Perform cross-validation
#' fit_cv <- taglasso_cv(X, A, tune_grid = lambda_grid,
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
taglasso_cv <- function(X, A, tune_grid, K = 5, folds = NULL, fit = FALSE,
                        refit = TRUE, ...) {

  # # check grid of hyperparameters
  # tune_args <- names(tune_grid)
  # indices_lambda <- pmatch(tune_args, c("lambda_cluster", "lambda_sparsity"),
  #                          nomatch = 0, duplicates.ok = FALSE)
  # if (indices_lambda[1] == 0)

  # initializations
  n <- nrow(X)
  if (is.null(folds)) folds <- cv_folds(n, K = K)
  fit <- isTRUE(fit)
  refit <- isTRUE(refit)
  if (!fit && !refit) stop("at least one of 'fit' and 'refit' must be TRUE")
  estimates <- c(if (fit) "fit", if (refit) "refit")

  # compute weights for cross-validation folds to be used for weighted average
  fold_weights <- sapply(folds, length)
  fold_weights <- fold_weights / sum(fold_weights)

  # compute scores
  scores_mat <- mapply(
    function(lambda_cluster, lambda_sparsity, ...) {
      evaluate_taglasso(X, A, lambda_cluster = lambda_cluster,
                        lambda_sparsity = lambda_sparsity, folds = folds,
                        fold_weights = fold_weights, estimates = estimates,
                        ...)
    },
    lambda_cluster = tune_grid$lambda_cluster,
    lambda_sparsity = tune_grid$lambda_sparsity,
    ...,
    SIMPLIFY = FALSE,
    USE.NAMES = FALSE
  )
  scores_mat <- do.call(rbind, scores_mat)

  # loop over estimates and find optimal scores
  out <- lapply(estimates, function(estimate) {
    # extract scores for current estimate
    scores <- scores_mat[, estimate]
    # find optimal combination of hyperparameters
    index_opt <- which.min(scores)
    tune_opt <- tune_grid[index_opt, ]
    # return as list
    list(scores = scores, index_opt = index_opt, tune_opt = tune_opt)
  })
  names(out) <- estimates

  # compute fit with optimal hyperparameters
  S <- cov(X)
  # FIXME: sparsity weights need to be recomputed here
  if (fit && refit && out$fit$index_opt == out$refit$index_opt) {
    # compute only one fit since the optimal hyperparameters are the same
    out$fit$final <- taglasso(
      S, A, lambda_cluster = out$fit$tune_opt$lambda_cluster,
      lambda_sparsity = out$fit$tune_opt$lambda_sparsity,
      refit = refit, ...
    )
    out$refit$final <- out$fit$final
  } else {
    # compute the fit with the corresponding optimal hyperparamters
    if (fit) {
      out$fit$final <- taglasso(
        S, A, lambda_cluster = out$fit$tune_opt$lambda_cluster,
        lambda_sparsity = out$fit$tune_opt$lambda_sparsity,
        refit = refit, ...
      )
    }
    if (refit) {
      out$refit$final <- taglasso(
        S, A, lambda_cluster = out$refit$tune_opt$lambda_cluster,
        lambda_sparsity = out$refit$tune_opt$lambda_sparsity,
        refit = refit, ...
      )
    }
  }

  # Finalize and return object
  out$inputs <- list(tune_grid = tune_grid, folds = folds, fit = fit,
                     refit = refit)
  class(out) <- "taglasso_cv"
  out

}
