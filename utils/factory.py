from models.bida import Learner


def get_model(model_name, args):
    if model_name == "bida":
        return Learner(args)
    raise ValueError(f"Unknown model: {model_name}")
