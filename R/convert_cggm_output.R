.convert_cggm_output <- function(object) {

  # Number of results to process
  n_results = length(object$cluster_counts)

  # Get the sum of the counts before the ith count
  cumulative_counts = rep(0, n_results)
  if (n_results > 1) {
    for (i in 2:n_results) {
      cumulative_counts[i] = cumulative_counts[i - 1] +
        object$cluster_counts[i - 1]
    }
  }

  # List containing the parts of each solution
  estimate <- vector("list", length = n_results)

  for (i in 1:n_results) {
    # Cluster (cumulative) counts for the ith result
    c_i = object$cluster_counts[i]
    cc_i = cumulative_counts[i]

    # Add list with the two relevant components of the current solution
    estimate[[i]] <- list(
      A = object$A[1:c_i, i],
      R = object$R[1:c_i, (cc_i + 1):(cc_i + c_i)]
    )
  }

  # Return converted output
  list(
    lambdas = object$lambdas,
    estimate = estimate,
    clusters = t(object$clusters),
    cluster_counts = object$cluster_counts,
    losses = object$losses,
    loss_progression = object$loss_progression
  )

}
