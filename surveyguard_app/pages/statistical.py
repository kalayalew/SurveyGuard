from surveyguard_app.common import header
from surveyguard_app.analysis_ui import analysis_specification, render_analysis, figure_controls

ws = header("Statistical analysis", "Configure unweighted hypothesis tests, correlations and regression models with explicit predictors and reference categories.")
spec = analysis_specification(ws, "statistical", kinds=["hypothesis", "correlation", "ols", "logit", "association"])
result = render_analysis(ws, "statistical", spec)
figure_controls(ws, "statistical", result, spec)
