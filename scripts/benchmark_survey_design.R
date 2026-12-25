# Independent base-R point and first-stage covariance calculations.
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
d$residence <- factor(d$residence, levels = c("Urban", "Rural"))
w <- d$sampling_weight
df_design <- length(unique(d$psu)) - length(unique(d$stratum))

cluster_cov <- function(values) {
  values <- as.matrix(values)
  total <- matrix(0, ncol(values), ncol(values))
  for (h in unique(d$stratum)) {
    ix <- d$stratum == h
    sums <- rowsum(values[ix, , drop = FALSE], d$psu[ix])
    m <- nrow(sums)
    N <- unique(d$population_psus[ix])
    total <- total + (1 - m/N) * m * cov(sums)
  }
  total
}
rows <- list()
add <- function(id, term, estimate, variance) {
  se <- sqrt(variance)
  data.frame(analysis_id=id, term=term, estimate=estimate, standard_error=se,
             ci_lower=estimate-qt(.975, df_design)*se, ci_upper=estimate+qt(.975, df_design)*se)
}
ratio <- function(id, y, member=rep(TRUE,nrow(d))) {
  w_domain <- w*member
  estimate <- weighted.mean(y[member],w[member])
  z <- w_domain*(y-estimate)/sum(w_domain)
  add(id,"value",estimate,cluster_cov(z)[1,1])
}
rows[[1]] <- ratio("income_mean",d$income)
rows[[2]] <- add("income_total","value",sum(w*d$income),cluster_cov(w*d$income)[1,1])
rows[[3]] <- ratio("employment",d$employed)
rows[[4]] <- ratio("rural_income",d$income,d$residence=="Rural")
rows[[5]] <- ratio("rural_employment",d$employed,d$residence=="Rural")
rural_total <- w*d$income*(d$residence=="Rural")
rows[[6]] <- add("rural_income_total","value",sum(rural_total),cluster_cov(rural_total)[1,1])

fit_rows <- function(id, model, logistic=FALSE) {
  X <- model.matrix(model)
  mu <- fitted(model)
  y <- model.response(model.frame(model))
  derivative <- if (logistic) mu*(1-mu) else rep(1,length(mu))
  bread <- solve(crossprod(X, X*(w*derivative)))
  meat <- cluster_cov(X*(w*(y-mu)))
  covariance <- bread %*% meat %*% bread
  add(id, names(coef(model)), coef(model), diag(covariance))
}
rows[[7]] <- fit_rows("income_model",lm(income~education+residence,data=d,weights=w))
rows[[8]] <- fit_rows("employment_model",glm(employed~education+residence,data=d,
                                           family=quasibinomial(),weights=w),TRUE)
write.csv(do.call(rbind,rows),args[2],row.names=FALSE)
