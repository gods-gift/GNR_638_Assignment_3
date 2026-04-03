from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit


class TentAdapter(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        if steps < 1:
            raise ValueError("At least one gradient step is required per forward pass.")
        self.episodic = episodic
        self.init_model_state, self.init_optimizer_state = (
            snapshot_model_and_optimizer(self.model, self.optimizer)
        )

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            predictions = adapt_on_batch(x, self.model, self.optimizer)
        return predictions

    def reset(self):
        if self.init_model_state is None or self.init_optimizer_state is None:
            raise RuntimeError("Reset called but no initial state was saved.")
        restore_model_and_optimizer(
            self.model,
            self.optimizer,
            self.init_model_state,
            self.init_optimizer_state,
        )


@torch.jit.script
def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


@torch.enable_grad()
def adapt_on_batch(x, model, optimizer):
    logits = model(x)
    loss = entropy_from_logits(logits).mean(0)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return logits


def gather_bn_params(model):
    param_list = []
    name_list = []
    for module_name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            for param_name, param in module.named_parameters():
                if param_name in ("weight", "bias"):
                    param_list.append(param)
                    name_list.append(f"{module_name}.{param_name}")
    return param_list, name_list


def snapshot_model_and_optimizer(model, optimizer):
    saved_model = deepcopy(model.state_dict())
    saved_optimizer = deepcopy(optimizer.state_dict())
    return saved_model, saved_optimizer


def restore_model_and_optimizer(model, optimizer, saved_model, saved_optimizer):
    model.load_state_dict(saved_model, strict=True)
    optimizer.load_state_dict(saved_optimizer)


def configure_model(model):
    model.train()
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.requires_grad_(True)
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
    return model


def verify_model(model):
    assert model.training, "tent needs train mode: call model.train()"
    grad_flags = [p.requires_grad for p in model.parameters()]
    assert any(grad_flags), "tent needs params to update: check which require grad"
    assert not all(grad_flags), "tent should not update all params: check which require grad"
    has_batch_norm = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert has_batch_norm, "tent needs normalization for its optimization"


Tent = TentAdapter
collect_params = gather_bn_params
copy_model_and_optimizer = snapshot_model_and_optimizer
load_model_and_optimizer = restore_model_and_optimizer
check_model = verify_model