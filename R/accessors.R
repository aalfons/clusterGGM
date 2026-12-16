# Reconstruct the estimated matrix from the parametrization in terms of A and R.
# This is the inverse of the matrix that was supplied to the estimator, which is
# the precision matrix for cggm() and the covariance matrix for cggm_cov(). Not
# an S3 method, so that it can also be applied to a result before its class has
# been set
.get_estimate <- function(object, index, refit) {

  if (is.null(index)) {
    estimate <- NULL
  } else {
    # Throw a warning if the solution index is not valid
    if (index <= 0 || index > object$n) {
      warning("not a valid index")
    }
    # Extract the requested solution
    which <- if (refit) "estimate_refit" else "estimate"
    estimate_list <- object[[which]]

    # Throw a warning if refitted solution is requested but doesn't exist
    if (is.null(estimate_list)) {
      warning("object doesn't contain a refitted solution")
    } else {
      # Convert R to matrix
      R <- as.matrix(estimate_list[[index]]$R)
      # If a nonzero sparsity penalty parameter was used, detect sparsity
      if (object$inputs$lambda_lasso > 0) {
        R[abs(R) < object$inputs$eps_lasso] = 0
      }
      # Put together matrix
      estimate <- .compute_Theta(
        R, estimate_list[[index]]$A, object$clusters[index, ] - 1
      )
      # Row and column names
      rownames(estimate) <- rownames(object$inputs$S)
      colnames(estimate) <- colnames(object$inputs$S)
    }
  }

  return(estimate)

}


# Extract the requested matrix, inverting the estimate if the other matrix was
# estimated
.get_target <- function(object, index, refit, target) {
  estimate <- .get_estimate(object, index, refit)
  if (is.null(estimate) || identical(object$matrix, target)) {
    return(estimate)
  } else return(solve(estimate))
}


# Select the solution of a cross validation result that an accessor function
# should operate on. Returns NULL if which is neither of the two branches
.cv_select <- function(object, which)
{
  if (is.null(which)) which = object$best

  if (identical(which, "fit")) {
    return(list(object = object$fit$final, index = object$fit$opt_index))
  } else if (identical(which, "refit")) {
    return(list(object = object$refit$final, index = object$refit$opt_index))
  }

  return(NULL)
}


#' Extract the Estimated Precision or Covariance Matrix
#'
#' Extract a (block-structured and sparse) precision or covariance matrix
#' obtained via the clusterpath estimator of the Gaussian graphical model
#' (CGGM).
#'
#' The estimator obtains either the precision matrix (see \code{\link{cggm}()})
#' or the covariance matrix (see \code{\link{cggm_cov}()}). Both accessor
#' functions can be applied regardless of which of the two was estimated, as
#' the estimate is inverted when the other matrix is requested. Note that,
#' inverting retains the block structure implied by the cluster assignment.
#'
#' @param object  an object from which to extract the precision or covariance
#' matrix.
#' @param index  an integer specifying the step along the clusterpath for which
#' to extract the precision or covariance matrix.
#' @param refit  a logical indicating whether to extract the solution with
#' (\code{TRUE}) or without (\code{FALSE}) the refitting step (see
#' \code{\link{cggm}()}). If \code{NULL} (the default), the \code{"CGGM"}
#' method returns the refitted solution if it exists and the solution without
#' the refitting step otherwise, whereas the \code{"CGGM_CV"} method returns
#' the solution with the better cross-validation score.
#' @param \dots  additional arguments are currently ignored.
#'
#' @return
#' The estimated precision matrix for \code{get_precision()} or the estimated
#' covariance matrix for \code{get_covariance()}.  The matrix is
#' block-structured and sparse if it is the one that was estimated, and
#' block-structured but in general not sparse if it is obtained by inverting the
#' estimate.
#'
#' For the \code{"CGGM_CV"} method (see \code{\link{cggm_cv}()}), the returned
#' matrix corresponds to the optimal values of the tuning parameters.
#'
#' @author Daniel J.W. Touw and Andreas Alfons
#'
#' @references
#' D.J.W. Touw, A. Alfons, P.J.F. Groenen and I. Wilms (2026) Clusterpath
#' Gaussian Graphical Modeling. \emph{Journal of Computational and Graphical
#' Statistics}. doi:10.1080/10618600.2026.2653764.
#'
#' @seealso
#' \code{\link{cggm}()}, \code{\link{cggm_cov}()}, \code{\link{cggm_cv}()}
#'
#' \code{\link{get_clusters}()}
#'
#' @example inst/doc/examples/example-get_precision.R
#'
#' @export
get_precision <- function(object, ...) UseMethod("get_precision")


#' @rdname get_precision
#' @method get_precision CGGM
#' @export
get_precision.CGGM <- function(object, index, refit = NULL, ...) {
  if (is.null(refit)) {
    # if the refitted solution exists, it is returned by default
    refit <- object$inputs$refit
  } else refit <- isTRUE(refit)
  .get_target(object, index, refit, target = "precision")
}


#' @rdname get_precision
#' @method get_precision CGGM_CV
#' @export
get_precision.CGGM_CV <- function(object, which = NULL, ...)
{
  selected = .cv_select(object, which)

  if (is.null(selected)) {
    return(NULL)
  }

  return(get_precision(selected$object, index = selected$index))
}


#' @rdname get_precision
#' @method get_precision taglasso
#' @export
get_precision.taglasso <- function(object, estimate = NULL,
                                   copy = c("pd", "cluster", "sparsity"),
                                   ...) {
  # initializations
  if (is.null(estimate)) {
    # if the refitted solution exists, it is returned by default
    estimate <- if (object$inputs$refit) "refit" else "fit"
  } else estimate <- match.arg(estimate, choices = c("fit", "refit"))
  copy <- match.arg(copy)
  # extract precision matrix
  object[[estimate]][[copy]]
}


#' @rdname get_precision
#' @method get_precision taglasso_cv
#' @export
get_precision.taglasso_cv <- function(object, estimate = NULL,
                                      copy = c("pd", "cluster", "sparsity"),
                                      ...) {
  # initializations
  if (is.null(estimate)) {
    # if the refitted solution exists, it is returned by default
    estimate <- if (object$inputs$refit) "refit" else "fit"
  } else estimate <- match.arg(estimate, choices = c("fit", "refit"))
  copy <- match.arg(copy)
  # extract precision matrix
  object[[estimate]]$final[[estimate]][[copy]]
}


#' @rdname get_precision
#' @export
get_covariance <- function(object, ...) UseMethod("get_covariance")


#' @rdname get_precision
#' @method get_covariance CGGM
#' @export
get_covariance.CGGM <- function(object, index, refit = NULL, ...) {
  if (is.null(refit)) {
    # if the refitted solution exists, it is returned by default
    refit <- object$inputs$refit
  } else refit <- isTRUE(refit)
  .get_target(object, index, refit, target = "covariance")
}


#' @rdname get_precision
#' @method get_covariance CGGM_CV
#' @export
get_covariance.CGGM_CV <- function(object, which = NULL, ...)
{
  selected = .cv_select(object, which)

  if (is.null(selected)) {
    return(NULL)
  }

  return(get_covariance(selected$object, index = selected$index))
}


#' @rdname get_precision
#' @method get_covariance taglasso
#' @export
get_covariance.taglasso <- function(object, refit = NULL, ...) {
  # always take the positive definite copy so that inversion is guaranteed
  precision <- get_precision(object, copy = "pd", refit = refit)
  solve(precision)
}


#' @rdname get_precision
#' @method get_covariance taglasso_cv
#' @export
get_covariance.taglasso_cv <- function(object, refit = NULL, ...) {
  # always take the positive definite copy so that inversion is guaranteed
  precision <- get_precision(object, copy = "pd", refit = refit)
  solve(precision)
}


#' Extract the Cluster Assignment
#'
#' Extract a cluster assignment obtained via the clusterpath estimator of the
#' Gaussian graphical model (CGGM).
#'
#' @param object  an object from which to extract the cluster assignment.
#' @param index  an integer specifying the step along the clusterpath for which
#' to extract the cluster assignment.
#' @param which  a character string specifying for which solution to extract
#' the cluster assignment.  Possible values are \code{"refit"} for the solution
#' including the refitting step (see \code{\link{cggm_refit}()}), or
#' \code{"fit"} for the solution without without the refitting step (see
#' \code{\link{cggm}()}).  If \code{NULL} (the default), the solution with the
#' better cross-validation score is used.
#' @param \dots  additional arguments are currently ignored.
#'
#' @return
#' An integer vector giving the obtained cluster assignment for each variable.
#'
#' For the \code{"CGGM_CV"} method (see \code{\link{cggm_cv}()}), the returned
#' cluster assignment corresponds to the optimal values of the tuning
#' parameters.
#'
#' @author Daniel J.W. Touw
#'
#' @references
#' D.J.W. Touw, A. Alfons, P.J.F. Groenen and I. Wilms (2026) Clusterpath
#' Gaussian Graphical Modeling. \emph{Journal of Computational and Graphical
#' Statistics}. doi:10.1080/10618600.2026.2653764.
#'
#' @seealso
#' \code{\link{cggm}()}, \code{\link{cggm_cov}()}, \code{\link{cggm_cv}()}
#'
#' \code{\link{get_precision}()}, \code{\link{get_covariance}()}
#'
#' @example inst/doc/examples/example-get_clusters.R
#'
#' @export
get_clusters <- function(object, ...) UseMethod("get_clusters")


#' @rdname get_clusters
#' @method get_clusters CGGM
#' @export
get_clusters.CGGM <- function(object, index, ...)
{
  clusters = NULL

  if (!is.null(index)) {
    # Throw a warning if the solution index is not valid
    if (index <= 0 || index > object$n) {
      warning("Not a valid index")
    } else {
      clusters = object$clusters[index, ]
    }
  }

  return(clusters)
}


#' @rdname get_clusters
#' @method get_clusters CGGM_CV
#' @export
get_clusters.CGGM_CV <- function(object, which = NULL, ...)
{
  selected = .cv_select(object, which)

  if (is.null(selected)) {
    return(NULL)
  }

  return(get_clusters(selected$object, index = selected$index))
}


#' @rdname get_clusters
#' @method get_clusters taglasso
#' @export
get_clusters.taglasso <- function(object, ...) object$clusters


#' @rdname get_clusters
#' @method get_clusters taglasso_cv
#' @export
get_clusters.taglasso_cv <- function(object, estimate = NULL, ...) {
  # initializations
  if (is.null(estimate)) {
    # if the refitted solution exists, it is returned by default
    estimate <- if (object$inputs$refit) "refit" else "fit"
  } else estimate <- match.arg(estimate, choices = c("fit", "refit"))
  # extract clusters
  object[[estimate]]$final$clusters
}


## Extract the Number of Clusters
get_n_clusters <- function(object, ...) UseMethod("get_n_clusters")
get_n_clusters.taglasso <- function(object, ...) object$n_clusters
