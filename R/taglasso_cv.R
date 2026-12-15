# Get list of argument names of a function, except for the first argument
# (if different from '...')
.get_arg_names <- function(fun) {
  arg_names <- names(formals(fun))
  if (length(arg_names) > 0L && arg_names[1L] == "...") arg_names
  else arg_names[-1]
}

# For a list of arguments to be supplied to a function, expand the argument
# names and drop arguments that don't exist
.expand_names <- function(args, fun, arg_names = NULL) {
  if (length(args) == 0L) args <- list()
  else {
    # obtain argument names of the function
    if (is.null(arg_names)) arg_names <- .get_arg_names(fun)
    # determine whether to drop nonexistent arguments: don't drop if '...'
    # occurs in the argument names
    drop <- all(arg_names != "...")
    # remove '...' for matching argument names
    arg_names <- setdiff(arg_names, "...")
    # use partial string matching to determine which arguments are provided
    names_args <- names(args)
    indices_args <- pmatch(names_args, arg_names, nomatch = 0L,
                           duplicates.ok = FALSE)
    # matches should be expanded
    expand <- indices_args > 0L
    names(args)[expand] <- arg_names[indices_args]
    # drop nonexistent arguments if '...' doesn't occur in argument names
    if (drop) {
      if (any(!expand)) warning("dropping nonexistent arguments")
      args <- args[expand]
    }
  }
  # return list of arguments with expanded names
  args
}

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


#' Cross-Validation for the Tree-Aggregated Graphical Lasso
#'
#' Perform cross-validation to select the tuning parameters of the
#' tree-aggregated graphical lasso (tag-lasso) estimator of the precision
#' matrix. Tuning parameters include the aggregation and sparsity parameters,
#' but also additional parameters for weight matrix of the sparsity penalty.
#' The scoring metric is the out-of-sample negative log-likelihood (lower is
#' better).
#'
#' @inheritParams taglasso
#' @inheritParams cv_folds
#' @param X  A numeric (\eqn{n \times p}{n x p})-dimensional matrix of \eqn{n}
#' observations on \eqn{p} variables.
## @param lambda_cluster  a numeric vector of candidate values for the
## aggregation parameter.
## @param lambda_sparsity a numeric vector of candidate values for the
## sparsity parameter.
#' @param tune_grid  A data frame containing the candidate values of tuning
#' parameters.  The column names must correspond to the names of the tuning
#' parameters, most notably \code{lambda_cluster} and \code{lambda_sparsity}
#' of function \code{\link{taglasso}()}. Additional tuning parameters are
#' passed on to function \code{W_sparsity_fun()} for constructing weights of
#' the sparsity penalty.  Partial string matching is used to match column names
#' to tuning parameters.
#' @param folds  A list of indices giving the blocks of observations to be
#' folded into training and test data during cross-validation, as returned
#' by \code{\link{cv_folds}()}.  If not \code{NULL}, this is preferred over
#' \code{K}.
#' @param cov_fun  A function for computing an estimate of the covariance
#' matrix.  It should expect the data matrix as its first argument.  The
#' default is \code{\link[stats]{cov}()} for the sample covariance matrix.
#' @param cov_args  A list of additional arguments to be passed to
#' \code{cov_fun()} for computing an estimate of the covariance matrix.
#' @param W_sparsity_fun  A function for obtaining a weight matrix for the
#' sparsity penalty.  It should expect an estimate of the covariance matrix
#' as its first argument.  The default is \code{\link{sparsity_weights}()}.
#' @param W_sparsity_args  A list of additional arguments to be passed to
#' \code{W_sparsity_fun()}.  The defaults result in unit weights equal to 1
#' for the offdiagonal elements, and weights equal to 0 for the diagonal
#' elements in order to exclude them from the sparsity penalty.
#' @param fit  A logical indicating whether to select optimal tuning
#' parameters for the estimator without the refitting step; see
#' \code{\link{taglasso}()}.  The default is \code{FALSE}. At least one
#' of \code{fit} and \code{refit} must be \code{TRUE}.
#' @param refit  A logical indicating whether to select optimal tuning
#' parameters for the estimator including the refitting step; see
#' \code{\link{taglasso}()}.  The default is \code{TRUE}.  At least one
#' of \code{fit} and \code{refit} must be \code{TRUE}.
#' @param \dots  Additional arguments to be passed down to
#' \code{\link{taglasso}()}.
#'
#' @return An object of class \code{"taglasso_cv"} with the following
#' components:
#' \item{fit}{A list with results for the estimator without the refitting step
#' (only returned if argument \code{fit = TRUE}). It consists of the following
#' components:
#' \itemize{
#' \item{\code{scores}} (a vector containing the cross-validation scores for
#' the different combination of tuning parameters)
#' \item{\code{index_opt}} (an integer giving the index of the optimal
#' combination of tuning parameters)
#' \item{\code{tune_opt}} (a data frame with a single row containing the
#' optimal combination of tuning parameters)
#' \item{\code{final}} (an object of class \code{"\link{taglasso}"} containing
#' the final estimate for the optimal combination of tuning parameters)
#' }
#' It is recommended to use the accessor functions
#' \code{\link{get_precision}()}, \code{\link{get_covariance}()}, and
#' \code{\link{get_clusters}()} to extract the corresponding information
#' on the final estimates.}
#' \item{refit}{Similar to \code{fit}, but for the estimator including the
#' refitting step (only returned if argument \code{refit = TRUE}).}
#' \item{inputs}{A list of (modified) inputs to the function, used internally.
#' It consists of the following components:
#' \itemize{
#' \item{\code{tune_grid}} (the data frame containing the candidate values of
#' tuning parameters)
#' \item{\code{K}} (the number of blocks for cross-validation)
#' \item{\code{folds}} (the list of indices giving the blocks of observations
#' for cross-validation)
#' \item{\code{cov_fun}} (the function for computing an estimate of the
#' covariance matrix)
#' \item{\code{cov_args}} (the list of additional arguments passed to
#' \code{cov_fun()})
#' \item{\code{W_sparsity_fun}} (the function for obtaining a weight matrix for
#' the sparsity penalty)
#' \item{\code{W_sparsity_args}} (the list of additional arguments passed to
#' \code{W_sparsity_fun()})
#' \item{\code{fit}} (whether optimal tuning parameters were selected for the
#' estimator without the refitting step)
#' \item{\code{fit}} (whether optimal tuning parameters were selected for the
#' estimator including the refitting step)
#' }}
#'
#' @author Andreas Alfons, Daniel J.W. Touw, and Ines Wilms
#'
#' @references
#' I. Wilms and J. Bien (2022) Tree-based Node Aggregation in Sparse Graphical
#' Models. \emph{Journal of Machine Learning Research}, \bold{23}(243), 1--36.
#' https://jmlr.org/papers/v23/21-0105.html
#'
#' @seealso
#' \code{\link{taglasso}()}
#'
#' \code{\link{sparsity_weights}()}
#'
#' \code{\link{get_precision}()}, \code{\link{get_covariance}()},
#' \code{\link{get_clusters}()}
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
#' @importFrom stats cov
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
  lambda_arg_names <- c("lambda_cluster", "lambda_sparsity")
  W_sparsity_arg_names <- .get_arg_names(W_sparsity_fun)
  tune_arg_names <- c(lambda_arg_names, W_sparsity_arg_names)
  tune_grid <- .expand_names(tune_grid, arg_names = tune_arg_names)
  # extract names of hyperparameters
  names_tune_grid <- names(tune_grid)
  # if no aggregation parameter is supplied, find suitable defaults
  if (!(lambda_arg_names[1] %in% names_tune_grid)) {
    # TODO: we may want to do something different here
    tune_grid[[lambda_arg_names[1]]] <- 0
  }
  # if no sparsity parameter is supplied, find suitable defaults
  if (!(lambda_arg_names[2] %in% names_tune_grid)) {
    # TODO: we may want to do something different here
    tune_grid[[lambda_arg_names[2]]] <- 0
  }
  # find names of hyperparameters for sparsity weights
  if ("..." %in% W_sparsity_arg_names) {
    # we can't match all argument names, so we pass them on
    names_tune_W_sparsity <- setdiff(names_tune_grid, lambda_arg_names)
  } else {
    # nonexistent argument names have been dropped from grid of hyperparameters
    names_tune_W_sparsity <- intersect(names_tune_grid, W_sparsity_arg_names)
  }

  # expand names of arguments for covariance estimator
  cov_args <- .expand_names(cov_args, fun = cov_fun)

  # expand names of arguments for sparsity weights and keep only those that
  # aren't hyperparameters
  W_sparsity_args <- .expand_names(W_sparsity_args,
                                   arg_names = W_sparsity_arg_names)
  keep <- setdiff(names(W_sparsity_args), names_tune_W_sparsity)
  W_sparsity_args <- if (length(keep) == 0) list() else W_sparsity_args[keep]

  # compute weights for cross-validation folds to be used for weighted average
  fold_weights <- sapply(folds, length)
  fold_weights <- fold_weights / sum(fold_weights)

  # compute scores
  n_tune_grid <- nrow(tune_grid)
  scores_mat <- lapply(seq_len(n_tune_grid), function(i, ...) {
    # extract aggregation and sparsity parameters
    lambda_cluster_i <- tune_grid[i, "lambda_cluster"]
    lambda_sparsity_i <- tune_grid[i, "lambda_sparsity"]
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
                       cov_args = cov_args,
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
    tune_opt <- tune_grid[index_opt, , drop = FALSE]
    # return as list
    list(scores = scores, index_opt = index_opt, tune_opt = tune_opt)
  })
  names(out) <- estimates

  # compute fit with optimal hyperparameters
  S <- .evaluate_fun(cov_fun, X, more_args = cov_args)
  if (fit && refit && out$fit$index_opt == out$refit$index_opt) {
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
                     cov_fun = cov_fun, cov_args = cov_args,
                     W_sparsity_fun = W_sparsity_fun,
                     W_sparsity_args = W_sparsity_args,
                     fit = fit, refit = refit)
  class(out) <- "taglasso_cv"
  out

}
