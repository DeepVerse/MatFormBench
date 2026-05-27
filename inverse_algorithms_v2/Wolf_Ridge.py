from .traditional_generic import TraditionalInverseRecommender


class WolfInverseRidgeRecommender(TraditionalInverseRecommender):
    def __init__(self, features, target, surrogate_params=None, objective_weights=None, random_state=42, **optimizer_params):
        super().__init__(
            features=features,
            target=target,
            optimizer_name="wolf_pack",
            surrogate_model="ridge",
            optimizer_params=optimizer_params,
            surrogate_params=surrogate_params,
            objective_weights=objective_weights,
            random_state=random_state,
        )
