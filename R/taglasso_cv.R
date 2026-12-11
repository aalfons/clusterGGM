# Evaluate a function with some arguments passed directly and others as a list
.evaluate_fun <- function(fun, ..., more_args = list()) {
  if (length(more_args) == 0) fun(...)
  else {
    args <- c(list(...), more_args)
    do.call(fun, args)
  }
}

# Evaluate tag-lasso on cross-validation folds
.evaluate_taglasso <- function(X, A, lambda_cluster, lambda_sparsity, folds,
                               fold_weights, cov_fun = cov, cov_args = list(),
                               W_sparsity_fun = sparsity_weights,
                               W_sparsity_args = list(adaptive = FALSE),
                               estimates = "refit", ...) {

  # initializations
  refit <- "refit" %in% estimates

  # compute scores in hold-out samples
  scores <- lapply(folds, function(indices) {

    # split data into estimation and hold-out sample
    X_estimation <- X[-indices, , drop = FALSE]
    X_holdout <- X[indices, , drop = FALSE]

    # compute covariance matrices on estimation and hold-out sample
    S_estimation <- .evaluate_fun(cov_fun, X_estimation, more_args = cov_args)
    S_holdout <- .evaluate_fun(cov_fun, X_holdout, more_args = cov_args)

    # compute sparsity weights
    W_sparsity <- .evaluate_fun(W_sparsity_fun, S_estimation,
                                more_args = W_sparsity_args)

    # fit method on the estimation sample
    fit <- taglasso(S_estimation, A, lambda_cluster = lambda_cluster,
                    lambda_sparsity = lambda_sparsity, W_sparsity = W_sparsity,
                    refit = refit, ...)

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
#' fit_cv <- taglasso_cv(X, A, tune_grid = lambda_grid, K = 5,
#'                       W_sparsity_args = list(adaptive = TRUE))
#'
#' # Extract precision matrix and cluster membership
#' round(get_precision(fit_cv), digits = 3)
#' get_clusters(fit_cv)
#'
#' @export
taglasso_cv <- function(X, A, tune_grid, K = 5, folds = NULL,
                        cov_fun = cov, cov_args = list(),
                        W_sparsity_fun = sparsity_weights,
                        W_sparsity_args = list(adaptive = FALSE),
                        fit = FALSE, refit = TRUE, ...) {

  # initializations
  n <- nrow(X)
  if (is.null(folds)) folds <- cv_folds(n, K = K)
  else K <- length(folds)
  fit <- isTRUE(fit)
  refit <- isTRUE(refit)
  if (!fit && !refit) stop("at least one of 'fit' and 'refit' must be TRUE")
  estimates <- c(if (fit) "fit", if (refit) "refit")

  # expand names of hyperparameters
  names_tune_grid <- names(tune_grid)
  lambda_arg_names <- c("lambda_cluster", "lambda_sparsity")
  cov_arg_names <- names(formals(cov_fun))[-1]
  W_sparsity_arg_names <- names(formals(W_sparsity_fun))[-1]
  tune_arg_names <- c(lambda_arg_names, cov_arg_names, W_sparsity_arg_names)
  indices_tune_grid <- pmatch(names_tune_grid, tune_arg_names, nomatch = 0,
                              duplicates.ok = FALSE)
  names(tune_grid) <- tune_arg_names[indices_tune_grid]
  # if no aggregation parameter is supplied, set it to zero
  if (all(indices_tune_grid != 1)) tune_grid[[lambda_arg_names[1]]] <- 0
  # if no sparsity parameter is supplied, set it to zero
  if (all(indices_tune_grid != 2)) tune_grid[[lambda_arg_names[2]]] <- 0
  # update names of hyperparameters
  names_tune_grid <- names(tune_grid)
  # find names of hyperparameters for covariance estimator and sparsity weights
  names_tune_cov <- intersect(names_tune_grid, cov_arg_names)
  names_tune_W_sparsity <- intersect(names_tune_grid, W_sparsity_arg_names)

  # expand names of arguments for covariance estimator
  if (length(cov_args) > 0) {
    names_cov_args <- names(cov_args)
    indices_cov_args <- pmatch(names_cov_args, cov_arg_names,
                               nomatch = 0, duplicates.ok = FALSE)
    names(cov_args) <- W_sparsity_arg_names[indices_cov_args]
    # keep only arguments that actually exist and that are not hyperparameters
    keep <- setdiff(intersect(names_cov_args, cov_arg_names),
                    names_tune_cov)
    cov_args <- if (length(keep) == 0) list() else cov_args[keep]
  }

  # expand names of arguments for sparsity weights
  if (length(W_sparsity_args) > 0) {
    names_W_sparsity_args <- names(W_sparsity_args)
    indices_W_sparsity_args <- pmatch(names_W_sparsity_args, W_sparsity_arg_names,
                                      nomatch = 0, duplicates.ok = FALSE)
    names(W_sparsity_args) <- W_sparsity_arg_names[indices_W_sparsity_args]
    # keep only arguments that actually exist and that are not hyperparameters
    keep <- setdiff(intersect(names_W_sparsity_args, W_sparsity_arg_names),
                    names_tune_W_sparsity)
    W_sparsity_args <- if (length(keep) == 0) list() else W_sparsity_args[keep]
  }

  # compute weights for cross-validation folds to be used for weighted average
  fold_weights <- sapply(folds, length)
  fold_weights <- fold_weights / sum(fold_weights)

  # compute scores
  n_tune_grid <- nrow(tune_grid)
  scores_mat <- lapply(seq_len(n_tune_grid), function(i, ...) {
    # extract aggregation and sparsity parameters
    lambda_cluster_i <- tune_grid[i, "lambda_cluster"]
    lambda_sparsity_i <- tune_grid[i, "lambda_sparsity"]
    # add hyperparameters for covariance estimator to list of arguments
    cov_args_i <- c(tune_grid[i, names_tune_cov, drop = FALSE],
                    cov_args)
    # add hyperparameters for sparsity weights to list of arguments
    W_sparsity_args_i <- c(tune_grid[i, names_tune_W_sparsity, drop = FALSE],
                           W_sparsity_args)
    # call internal function to evaluate tag-lasso with current hyperparameters
    .evaluate_taglasso(X, A,
                       lambda_cluster = lambda_cluster_i,
                       lambda_sparsity = lambda_sparsity_i,
                       folds = folds,
                       fold_weights = fold_weights,
                       cov_fun = cov_fun,
                       cov_args = cov_args_i,
                       W_sparsity_fun = W_sparsity_fun,
                       W_sparsity_args = W_sparsity_args_i,
                       estimates = estimates,
                       ...)
  })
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
  if (fit && refit && out$fit$index_opt == out$refit$index_opt) {
    # add hyperparameters for covariance estimator to list of arguments
    cov_args_opt <- c(out$fit$tune_opt[, names_tune_cov, drop = FALSE],
                      cov_args)
    S <- .evaluate_fun(cov_fun, X, more_args = cov_args_opt)
    # add hyperparameters for sparsity weights to list of arguments
    W_sparsity_args_opt <- c(out$fit$tune_opt[, names_tune_W_sparsity, drop = FALSE],
                             W_sparsity_args)
    # obtain sparsity weights
    W_sparsity <- .evaluate_fun(W_sparsity_fun, S,
                                more_args = W_sparsity_args_opt)
    # compute only one fit since the optimal hyperparameters are the same
    out$fit$final <- taglasso(
      S, A, lambda_cluster = out$fit$tune_opt$lambda_cluster,
      lambda_sparsity = out$fit$tune_opt$lambda_sparsity,
      W_sparsity = W_sparsity, refit = refit, ...
    )
    out$refit$final <- out$fit$final
  } else {
    # optimal hyperparameters are different for with and without refitting
    if (fit) {
      # add hyperparameters for covariance estimator to list of arguments
      cov_args_opt <- c(out$fit$tune_opt[, names_tune_cov, drop = FALSE],
                        cov_args)
      S <- .evaluate_fun(cov_fun, X, more_args = cov_args_opt)
      # add hyperparameters for sparsity weights to list of arguments
      W_sparsity_args_opt <- c(out$fit$tune_opt[, names_tune_W_sparsity, drop = FALSE],
                               W_sparsity_args)
      # obtain sparsity weights
      W_sparsity <- .evaluate_fun(W_sparsity_fun, S,
                                  more_args = W_sparsity_args_opt)
      # compute tag-lasso with the optimal hyperparameters
      out$fit$final <- taglasso(
        S, A, lambda_cluster = out$fit$tune_opt$lambda_cluster,
        lambda_sparsity = out$fit$tune_opt$lambda_sparsity,
        W_sparsity = W_sparsity, refit = refit, ...
      )
    }
    if (refit) {
      # add hyperparameters for covariance estimator to list of arguments
      cov_args_opt <- c(out$refit$tune_opt[, names_tune_cov, drop = FALSE],
                        cov_args)
      S <- .evaluate_fun(cov_fun, X, more_args = cov_args_opt)
      # add hyperparameters for sparsity weights to list of arguments
      W_sparsity_args_opt <- c(out$refit$tune_opt[, names_tune_W_sparsity, drop = FALSE],
                               W_sparsity_args)
      # obtain sparsity weights
      W_sparsity <- .evaluate_fun(W_sparsity_fun, S,
                                  more_args = W_sparsity_args_opt)
      # compute tag-lasso with the optimal hyperparameters
      out$refit$final <- taglasso(
        S, A, lambda_cluster = out$refit$tune_opt$lambda_cluster,
        lambda_sparsity = out$refit$tune_opt$lambda_sparsity,
        refit = refit, ...
      )
    }
  }

  # Finalize and return object
  out$inputs <- list(tune_grid = tune_grid, K = K, folds = folds,
                     cov_fun, cov_args = cov_args,
                     W_sparsity_fun = W_sparsity_fun,
                     W_sparsity_args = W_sparsity_args,
                     fit = fit, refit = refit)
  class(out) <- "taglasso_cv"
  out

}
