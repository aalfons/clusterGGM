#' Tree-Aggregated Graphical Lasso
#'
#' Compute the tree-aggregated graphical lasso (tag-lasso) estimator of the
#' precision matrix for fixed values of the tuning parameters.
#'
#' @param X An (\eqn{n}x\eqn{p})-matrix of \eqn{p} variables and \eqn{n}
#' observations.
#' @param A An (\eqn{p}x\eqn{|T|})- binary matrix incorporating the tree-based
#' aggregation structure.
#' @param pendiag Logical indicator whether or not to penalize the diagonal in
#' Omega. The default is \code{FALSE} (no penalization of the diagonal)
#' @param lambda_cluster Aggregation tuning parameter.
#' @param lambda_sparsity Sparsity tuning parameter.
#' @param adaptive Logical indicator whether an adaptive lasso type of sparsity
#' penalty should be used or not. Default is FALSE.
#' @param power_adaptive Power for the weights in the adaptive lasso type of
#' sparsity penalty. Default is one.
#' @param W_sparsity An (\eqn{p}x\eqn{p})-matrix of weights for the sparsity
#' penalty term. Only relevant if adaptive = TRUE
#' @param rho Starting value for the LA-ADMM tuning parameter. Default is 0.01;
#' will be locally adjusted via LA-ADMM.
#' @param it_in Number of inner stages of the LA-ADMM algorithm. If
#' \code{refit = TRUE}, this can also be a vector of length 2, with the second
#' element giving the number of inner stages of the LA-ADMM algorithm for
#' refitting. The default is 100 for both.
#' @param it_out Number of outer stages of the LA-ADMM algorithm. If
#' \code{refit = TRUE}, this can also be a vector of length 2, with the second
#' element giving the number of outer stages of the LA-ADMM algorithm for
#' refitting. The default is 10 for both.
#' @param refit Logical indicator whether refitting subject to sparsity and
#' aggregation constraints is done or not. The default is \code{TRUE}.
#'
#' @return A list with the following components:
## \item{omega_full}{Estimated (\eqn{p}x\eqn{p}) precision matrix.}
#' \item{fit}{Fitted object from LA_ADMM_taglasso_export cpp function, for
#' internal use now.}
#' \item{refit}{Fitted object from refit_LA_ADMM_export cpp function,
#' for internal use now.}
#' \item{clusters}{Numeric vector indicating the cluster groups for each of the
#' \eqn{p} original variables.}
## \item{sparsity}{The \eqn{p}x\eqn{p} matrix indicating the sparsity pattern
## in Omega (1=nonzero, 0=zero).}
#' \item{inputs}{A list of the inputs of the function.}
#'
#' @note The function interface and output structure are still experimental and
#' may change in the next version.
#'
#' @author Ines Wilms and Jacob Bien, modifications by Andreas Alfons
#'
#' @references
#' I. Wilms and J. Bien (2022) Tree-based Node Aggregation in Sparse Graphical
#' Models. \emph{Journal of Machine Learning Research}, \bold{23}(243), 1--36.
#' https://jmlr.org/papers/v23/21-0105.html
#'
#' @seealso \code{\link{cv_taglasso}()}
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
#' # Estimate the covariance matrix
#' S <- cov(X)
#'
#' # Realistic tree structure that contains the true solution
#' A <- cbind(
#'   diag(5), c(0, 1, 1, 0, 0), c(0, 0, 0, 1, 1),
#'   c(1, 1, 1, 0, 0), rep(1, 5)
#' )
#'
#' # Estimate the precision matrix for fixed values of the
#' # aggregation and sparsity parameters
#' fit <- taglasso(S, A, lambda_cluster = 0.2, lambda_sparsity = 0.1)
#'
#' # Extract precision matrix and cluster membership
#' round(get_precision(fit), digits = 3)
#' get_clusters(fit)
#'
## @importFrom stats cov
#' @importFrom Rcpp evalCpp
#' @useDynLib clusterGGM
#' @export
taglasso <- function(#X,
                     S, A, #pendiag = FALSE,
                     lambda_cluster, lambda_sparsity,
                     # adaptive = FALSE, power_adaptive = 1,
                     W_sparsity = NULL,
                     rho = 0.01, it_in = 100, it_out = 10, refit = TRUE) {

  #### Preliminaries ####
  # Dimensions
  # p <- ncol(X)
  # n <- nrow(X)
  # S <- stats::cov(X)
  p <- nrow(S)
  ominit <- matrix(0, p, p)
  gaminit <- matrix(0, ncol(A), nrow(A))

  ## Other initializations
  if (is.null(W_sparsity)) {
    W_sparsity <- sparsity_weights(S, adaptive = FALSE, diagonal = FALSE)
  }
  refit <- isTRUE(refit)
  if (refit) {
    it_in <- rep_len(it_in, length.out = 2)
    it_out <- rep_len(it_out, length.out = 2)
  } else {
    it_in <- rep_len(it_in, length.out = 1)
    it_out <- rep_len(it_out, length.out = 1)
  }

  # if(is.null(W_sparsity) && adaptive) {
  #   # Compute the weight matrix
  #   W_sparsity = abs(1/solve(S))^power_adaptive
  # }
  #
  # if(!adaptive) {
  #   # no weights if standard lasso type of penalty
  #   W_sparsity <- matrix(1, p, p)
  # }

  #### Preliminaries for the A matrix ####
  A_precompute <- preliminaries_for_refit_in_R(A = A)

  #### tag-lasso ####
  estimate <- LA_ADMM_taglasso_export(it_out = it_out[1], it_in = it_in[1],
                                      S = S, W_sparsity = W_sparsity,
                                      A = A, Atilde = A_precompute$Atilde,
                                      A_for_gamma = A_precompute$A_for_gamma,
                                      A_for_B = A_precompute$A_for_B,
                                      C = A_precompute$C,
                                      C_for_D = A_precompute$C_for_D,
                                      lambda1 = lambda_cluster,
                                      lambda2 = lambda_sparsity,
                                      rho = rho, #pendiag = pendiag,
                                      init_om = ominit, init_u1 = ominit,
                                      init_u2 = ominit, init_u3 = ominit,
                                      init_gam = gaminit, init_u4 = gaminit,
                                      init_u5 = gaminit)

  #### Level of aggregation and clusters ####
  Z <- which(!apply(estimate$Gamma, 1, function(U) all(U == 0)))
  if(length(Z) == 0) {
    Z <- nrow(estimate$Gamma)
  }
  AZ <- A[, Z]
  gam1_red <- estimate$Gamma[Z, ]
  if(length(Z) == 1) {
    AZ <- matrix(AZ, p, 1)
    gam1_red <- matrix(gam1_red, 1, p)
  }
  unique_rows <- unique(AZ)
  K <- nrow(unique_rows)  # Number of nodes in aggregated network
  clusters <- rep(NA, K)
  for(i in 1:K) {
    check <- apply(AZ, 1, unique_rows = unique_rows,
                   function(unique_rows, X) all(X == unique_rows[i, ]))
    clusters[which(check)] <- i
  }
  names(clusters) <- colnames(X)

  #### Level of sparsity ####
  om_P <- (estimate$sparsity != 0) * 1  # 1 if non-zero
  # if(!pendiag) {
  #   diag(om_P) <- 1  # Diagonal elements are also estimated and are in D
  # }

  if(refit) {
    ##### Refit subject to aggregation and sparsity constraints of tag-lasso ####
    gaminit_refit <- matrix(0, ncol(AZ), nrow(AZ))
    prelims_refit <- preliminaries_for_refit_in_R(AZ)
    estimate_refit <- refit_LA_ADMM_export(it_out = it_out[2], it_in = it_in[2],
                                           S = S, A =  AZ, Atilde = prelims_refit$Atilde,
                                           A_for_gamma = prelims_refit$A_for_gamma,
                                           A_for_B = prelims_refit$A_for_B,
                                           C = prelims_refit$C,
                                           C_for_D = prelims_refit$C_for_D,
                                           omP = om_P, rho = rho, init_om = ominit,
                                           init_u1 = ominit, init_u2 = ominit,
                                           init_u3 = ominit, init_gam = gaminit_refit,
                                           init_u4 = gaminit_refit,
                                           init_u5 = gaminit_refit)

    # omega_full <- refit$om1

    # CODE TO RE-ORDER OMEGA TO BETTER VISUALIZE the CLUSTERS
    #### Full and Aggregated Precision Matrix  ####
    # omega_block <- AZ%*%refit$gam1 # gam 1 : Groupwise soft-thresholding
    # rownames(omega_block) <- colnames(omega_block) <- paste0("p", 1:p)
    # d <- diag(refit$D)
    # re_order <- c()
    # M <- matrix(0, p, K) # Membership matrix
    # rownames(M) <- colnames(X)
    # for(i.c in 1:K){
    #   re_order <- c(re_order, which(clusters==i.c))
    #   M[which(clusters==i.c), i.c] = 1
    # }

    # omega_block_re_order <- omega_block[re_order, re_order]
    # omega_block_re_order[lower.tri(omega_block_re_order)] <- t(omega_block_re_order)[lower.tri(omega_block_re_order)]
    # colnames(omega_block_re_order) <- rep("", ncol(omega_block_re_order))
    # nbr_variables <- 0
    # counter <- 1
    # # d_agg <- rep(NA, K)
    # for(i in 1:K){
    #   colnames(omega_block_re_order)[1+nbr_variables] <- counter
    #   nbr_variables <- nbr_variables + length(which(sort(clusters)==i))
    #   # d_agg[i] <- mean(d[which(sort(clusters)==i)])
    #   counter = counter + 1
    # }
    # om_hat_full <- round(omega_block_re_order, 2) + diag(d[re_order])
    # rownames(om_hat_full) <- colnames(X)
    # colnames(om_hat_full) <- colnames(omega_block_re_order)

  } else {
    # omega_full <- estimate$om1
    estimate_refit <- NULL
  }

  # Construct and return object
  inputs <- list(
    lambda_cluster = lambda_cluster, lambda_sparsity = lambda_sparsity,
    W_sparsity = W_sparsity, rho = rho, it_in = it_in, it_out = it_out,
    refit = refit
  )
  out <- list(
    "fit" = estimate, "refit" = estimate_refit,
    "clusters" = clusters, n_clusters = K, inputs = inputs
  )
  class(out) <- "taglasso"
  out

}


###############################################################################################################################
##################################################### AUX FUNCTIONS ###########################################################
###############################################################################################################################

preliminaries_for_refit_in_R <- function(A) {
  # Preliminaries on A to be used when solving for D, Omega^{(2)} and Gamma^{(2)}
  z <- ncol(A)
  p <- nrow(A)
  Atilde <- rbind(A, diag(1, z))
  A_for_gamma <- solve(t(A)%*%A + diag(1, z)) %*% cbind(t(A), diag(1, z))
  A_for_B <- diag(1, p+z) - Atilde%*% solve(t(Atilde)%*%Atilde) %*%t(Atilde)
  C <- t(cbind(diag(1, p), matrix(0, p, z))) - Atilde%*%solve(t(Atilde)%*%Atilde)%*%t(A)
  C_for_D <- solve(diag(diag(t(C)%*%C)))
  out <- list("A_for_gamma" = A_for_gamma, "Atilde" = Atilde,
              "A_for_B" = A_for_B, "C" = C, "C_for_D" = C_for_D)
}
