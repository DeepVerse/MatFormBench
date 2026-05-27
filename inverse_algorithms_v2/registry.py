from .GA_Ridge import GAInverseRidgeRecommender
from .GA_GPR import GAInverseGPRRecommender
from .GA_SVR import GAInverseSVRRecommender

from .PSO_Ridge import PSOInverseRidgeRecommender
from .PSO_GPR import PSOInverseGPRRecommender
from .PSO_SVR import PSOInverseSVRRecommender

from .MC_Ridge import MCInverseRidgeRecommender
from .MC_GPR import MCInverseGPRRecommender
from .MC_SVR import MCInverseSVRRecommender

from .SA_Ridge import SAInverseRidgeRecommender
from .SA_GPR import SAInverseGPRRecommender
from .SA_SVR import SAInverseSVRRecommender

from .Wolf_Ridge import WolfInverseRidgeRecommender
from .Wolf_GPR import WolfInverseGPRRecommender
from .Wolf_SVR import WolfInverseSVRRecommender

from .ACO_Ridge import ACOInverseRidgeRecommender
from .ACO_GPR import ACOInverseGPRRecommender
from .ACO_SVR import ACOInverseSVRRecommender

from .Firefly_Ridge import FireflyInverseRidgeRecommender
from .Firefly_GPR import FireflyInverseGPRRecommender
from .Firefly_SVR import FireflyInverseSVRRecommender

from .BO import BOInverseRecommender
from .GAN import GANInverseGenerator
from .VAE import VAEInverseGenerator
from .Diffusion import DiffusionInverseGenerator
from .LLM_Prior import LLMPriorInverseGenerator
from .DeepSeek_API import DeepSeekAPIInverseRecommender
from .LLM_Direct_API import DeepSeekDirect5InverseRecommender, KimiDirect5InverseRecommender, GLMDirect5InverseRecommender


ALGORITHM_REGISTRY = {
    ("genetic_algorithm", "ridge"): GAInverseRidgeRecommender,
    ("genetic_algorithm", "gpr"): GAInverseGPRRecommender,
    ("genetic_algorithm", "svr"): GAInverseSVRRecommender,

    ("particle_swarm_optimization", "ridge"): PSOInverseRidgeRecommender,
    ("particle_swarm_optimization", "gpr"): PSOInverseGPRRecommender,
    ("particle_swarm_optimization", "svr"): PSOInverseSVRRecommender,

    ("monte_carlo", "ridge"): MCInverseRidgeRecommender,
    ("monte_carlo", "gpr"): MCInverseGPRRecommender,
    ("monte_carlo", "svr"): MCInverseSVRRecommender,

    ("simulated_annealing", "ridge"): SAInverseRidgeRecommender,
    ("simulated_annealing", "gpr"): SAInverseGPRRecommender,
    ("simulated_annealing", "svr"): SAInverseSVRRecommender,

    ("wolf_pack", "ridge"): WolfInverseRidgeRecommender,
    ("wolf_pack", "gpr"): WolfInverseGPRRecommender,
    ("wolf_pack", "svr"): WolfInverseSVRRecommender,

    ("ant_colony_optimization", "ridge"): ACOInverseRidgeRecommender,
    ("ant_colony_optimization", "gpr"): ACOInverseGPRRecommender,
    ("ant_colony_optimization", "svr"): ACOInverseSVRRecommender,

    ("firefly_algorithm", "ridge"): FireflyInverseRidgeRecommender,
    ("firefly_algorithm", "gpr"): FireflyInverseGPRRecommender,
    ("firefly_algorithm", "svr"): FireflyInverseSVRRecommender,

    # Standalone algorithms: no external forward surrogate_model is attached.
    ("bayesian_optimization", "none"): BOInverseRecommender,
    ("bo", "none"): BOInverseRecommender,
    ("gan", "none"): GANInverseGenerator,
    ("vae", "none"): VAEInverseGenerator,
    ("diffusion_model", "none"): DiffusionInverseGenerator,
    ("diffusion", "none"): DiffusionInverseGenerator,
    ("llm_prior_search", "none"): LLMPriorInverseGenerator,
    ("llm", "none"): LLMPriorInverseGenerator,
    ("deepseek_api_prior", "none"): DeepSeekAPIInverseRecommender,
    ("deepseek", "none"): DeepSeekAPIInverseRecommender,
    ("deepseek_direct_5", "none"): DeepSeekDirect5InverseRecommender,
    ("deepseek_direct", "none"): DeepSeekDirect5InverseRecommender,
    ("kimi_direct_5", "none"): KimiDirect5InverseRecommender,
    ("kimi_direct", "none"): KimiDirect5InverseRecommender,
    ("glm_direct_5", "none"): GLMDirect5InverseRecommender,
    ("glm_direct", "none"): GLMDirect5InverseRecommender,

}


def get_algorithm_class(optimizer_name: str, surrogate_name: str = "none"):
    surrogate_name = surrogate_name or "none"
    key = (optimizer_name.strip().lower(), surrogate_name.strip().lower())
    if key not in ALGORITHM_REGISTRY:
        supported = ", ".join([f"{opt}+{sur}" for opt, sur in ALGORITHM_REGISTRY.keys()])
        raise NotImplementedError(
            f"Unsupported algorithm combination: optimizer={optimizer_name}, "
            f"surrogate_model={surrogate_name}. Supported combinations: {supported}"
        )
    return ALGORITHM_REGISTRY[key]
