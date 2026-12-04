"""Fold-invariant regularization for the two linear main-model regressors."""

from sklearn.linear_model import ElasticNet

from main_model import make_ml_pipelines


RIDGE_ALPHA = 453.48785081285916
ELASTIC_ALPHA = 0.0059316562159696905
ELASTIC_RATIO = 0.1


def fixed_regularization_metadata():
    return {
        'scope': 'same_across_folds',
        'Ridge': {'alpha': RIDGE_ALPHA},
        'ElasticNet': {'alpha': ELASTIC_ALPHA, 'l1_ratio': ELASTIC_RATIO},
    }


def make_fixed_ml_pipelines():
    pipelines = make_ml_pipelines()
    # A singleton candidate retains the RidgeCV numerical fitting path.
    pipelines[0].set_params(model__alphas=[RIDGE_ALPHA])
    elastic_cv = pipelines[2].named_steps['model']
    # ElasticNetCV uses these settings for its final ElasticNet fit.
    elastic = ElasticNet(
        alpha=ELASTIC_ALPHA,
        l1_ratio=ELASTIC_RATIO,
        fit_intercept=elastic_cv.fit_intercept,
        precompute=False,
        copy_X=elastic_cv.copy_X,
        max_iter=elastic_cv.max_iter,
        tol=elastic_cv.tol,
        positive=elastic_cv.positive,
        random_state=elastic_cv.random_state,
        selection=elastic_cv.selection,
    )
    pipelines[2].set_params(model=elastic)
    return pipelines
