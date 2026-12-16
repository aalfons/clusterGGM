#' @title Construct a grid of values for a regularization parameter
#'
#' @description Construct a grid of values for a regularization parameter in
#' the sparse clusterpath estimator of the Gaussian graphical model (CGGM) or
#' the tree-aggregated graphical lasso (tag-lasso) estimator, in which each
#' step is increasing or decreasing according to a given multiplication factor
#' compared to the previous step.
#'
#' @param bounds  A numeric vector of length two giving the smallest and
#' largest value of the regularization parameter.
#' @param n_values  A positive integer giving the number of values for the
#' regularization parameter to be generated.
#' @param factor  Numeric; multiplication factor larger than 0 to be used to
#' construct the values of the regularization parameter. That is, each step is
#' increasing or decreasing according to this multiplication factor compared to
#' the previous step. The default is 2 so that each step is twice as large as
#' the previous step. Set this to 1 for a linear grid of equal step size.
#'
#' @return A numeric vector of values for a regularization parameter.
#'
#' @author Andreas Alfons
#'
#' @seealso \code{\link{cggm}()}, \code{\link{cggm_cv}()},
#'
#' \code{\link{taglasso}()}, \code{\link{cv_taglasso}()}
#'
#' @examples
#' # increasing values and step size
#' lambda_grid(c(0, 1), factor = 2)
#'
#' # decreasing values and step size
#' lambda_grid(c(1, 0), factor = 0.5)
#'
#' @export
lambda_grid <- function(bounds, n_values = 10, factor = 2) {
  if (factor == 1) grid <- seq(bounds[1], bounds[2], length.out = n_values)
  else {
    # obtain denominator for base length
    if (factor == 2) denominator <- 2^(n_values-1) - 1
    else denominator <- sum(factor^seq(0, n_values-2))
    # compute base length
    l <- diff(bounds) / denominator
    # initialize grid
    grid <- c(bounds[1], rep.int(NA_real_, n_values-2), bounds[2])
    for (i in seq(2, n_values-1)) {
      grid[i] <- grid[i-1] + factor^(i-2)*l
    }
  }
  # return grid of values
  grid
}


# binary search for smallest aggregation parameters that aggregates all
# variables into one cluster
#' @export
lambda_cluster_0 <- function(S, tol = 0.05, max_it = 50, fun = taglasso,
                             arg_name = "lambda_cluster", ...) {

  # initializations
  args <- list(...)
  lower <- 0
  n_clusters_lower <- nrow(S)

  # determine upper bound that aggregates all variables into one cluster
  upper <- 1
  continue <- TRUE
  it <- 0L
  while (continue && it < max_it) {
    # fit method with current upper bound
    args[[arg_name]] <- upper
    fit_upper <- .evaluate_fun(fun, S, more_args = args)
    n_clusters_upper <- get_n_clusters(fit_upper)
    if (n_clusters_upper == 1L) {
      # we found an initial upper bound
      continue <- FALSE
    } else {
      # update lower bound to current upper bound
      lower <- upper
      n_clusters_lower <- n_clusters_upper
      # double the current upper bound
      upper <- 2 * upper
    }
    # increase counter
    it <- it + 1
  }

  # binary search
  it <- 0
  length <- upper - lower
  while (length >= tol && it < max_it) {
    # fit method with regularization parameter halfway in between
    tmp <- (upper + lower) / 2
    args[[arg_name]] <- tmp
    fit_tmp <- .evaluate_fun(fun, S, more_args = args)
    n_clusters_tmp <- get_n_clusters(fit_tmp)
    # update lower or upper bound depending on the resulting number of clusters
    if (n_clusters_tmp == n_clusters_upper) {
      upper <- tmp
      n_clusters_upper <- n_clusters_tmp
    } else {
      lower <- tmp
      n_clusters_lower <- n_clusters_tmp
    }
    # update length of interval and increase counter
    length <- upper - lower
    it <- it + 1
  }

  # return smallest value that aggregates all variables into one cluster
  upper

}


## find smallest sparsity parameter that sets all edges to 0 in graphical lasso
#' @export
lambda_sparsity_0 <- function(S) {
  S_offdiagonal <- S[lower.tri(S)]
  max(abs(S_offdiagonal))
}
