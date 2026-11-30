"""Measure the contribution of each context feature on the same pilot rows."""

from datetime import date

from threadpoolctl import threadpool_limits

try:
    from .train_peak_models import (
        CONTEXT_FIELDS, GRIDS, PERIODS, ROOT, best_threshold, fit_candidate,
        load_data, validation_metrics, write_csv,
    )
except ImportError:
    from train_peak_models import (
        CONTEXT_FIELDS, GRIDS, PERIODS, ROOT, best_threshold, fit_candidate,
        load_data, validation_metrics, write_csv,
    )


def main():
    processed = ROOT / "data/processed"
    train = load_data(processed / "peak_train_context.csv", date(2023, 1, 1), PERIODS["train"][1],
                      context_features=CONTEXT_FIELDS)
    validation = load_data(processed / "peak_validation_context.csv", *PERIODS["validation"],
                           context_features=CONTEXT_FIELDS)
    y = validation["peak_next_7d"].to_numpy()
    # Use the previously selected 2023–2024 global Random Forest and keep it fixed.
    params = GRIDS["random_forest"][1]
    event, prior_peak = CONTEXT_FIELDS
    variants = {
        "no_context": (),
        "scheduled_events": (event,),
        "previous_year_peak": (prior_peak,),
        "both_context_features": CONTEXT_FIELDS,
    }
    results = []
    domains = ["all", *sorted(validation["domain"].unique())]
    with threadpool_limits(limits=2):
        for variant, fields in variants.items():
            _, probabilities = fit_candidate(train, validation, "random_forest", params, False,
                                             "global", context_features=fields)
            threshold = best_threshold(y, probabilities)
            for domain in domains:
                mask = slice(None) if domain == "all" else validation["domain"].eq(domain).to_numpy()
                scores = validation_metrics(y[mask], probabilities[mask], threshold)
                results.append(dict(variant=variant, domain=domain, **scores))
            overall = results[-len(domains)]
            print(f"{variant}: AP={overall['average_precision']:.4f}, ROC AUC={overall['roc_auc']:.4f}", flush=True)
    report = ROOT / "reports/peak_validation_context/context_comparison.csv"
    write_csv(report, list(results[0]), results)


if __name__ == "__main__":
    main()
