"""
TDD tests for optimizer module.

Run: pytest test_optimizer.py -v
"""
import pytest
import torch
import torch.nn as nn


class DummyModel(nn.Module):
    """Simple model for testing optimizer creation."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)

    def forward(self, x):
        return self.linear(x)


@pytest.fixture
def config():
    """Sample config for testing."""
    return {
        'optimizer': {
            'lr': 3e-4,
            'weight_decay': 0.1,
            'betas': [0.9, 0.95],
        },
        'scheduler': {
            'warmup_steps': 100,
            'max_steps': 1000,
            'min_lr': 1e-5,
        },
    }


@pytest.fixture
def model():
    """Create dummy model for testing."""
    return DummyModel()


class TestCreateOptimizer:
    """Tests for create_optimizer function."""

    def test_creates_adamw(self, model, config):
        """Should create an AdamW optimizer."""
        from optimizer import create_optimizer
        opt = create_optimizer(model, config)
        assert isinstance(opt, torch.optim.AdamW)

    def test_correct_learning_rate(self, model, config):
        """Should use lr from config."""
        from optimizer import create_optimizer
        opt = create_optimizer(model, config)
        assert opt.param_groups[0]['lr'] == 3e-4

    def test_correct_weight_decay(self, model, config):
        """Should use weight_decay from config."""
        from optimizer import create_optimizer
        opt = create_optimizer(model, config)
        assert opt.param_groups[0]['weight_decay'] == 0.1

    def test_correct_betas(self, model, config):
        """Should use betas from config as tuple."""
        from optimizer import create_optimizer
        opt = create_optimizer(model, config)
        assert opt.param_groups[0]['betas'] == (0.9, 0.95)


class TestCreateScheduler:
    """Tests for create_scheduler function."""

    def test_warmup_starts_at_zero(self, model, config):
        """LR should start near zero at step 0."""
        from optimizer import create_optimizer, create_scheduler, get_lr
        opt = create_optimizer(model, config)
        scheduler = create_scheduler(opt, config)

        # At step 0, LR should be ~0 (actually 0/100 * base_lr)
        assert get_lr(opt) == pytest.approx(0.0, abs=1e-8)

    def test_warmup_linear_increase(self, model, config):
        """LR should increase linearly during warmup."""
        from optimizer import create_optimizer, create_scheduler, get_lr

        base_lr = config['optimizer']['lr']
        warmup_steps = config['scheduler']['warmup_steps']

        # Step through warmup at different points
        for step in [25, 50, 75]:
            opt = create_optimizer(model, config)
            scheduler = create_scheduler(opt, config)
            for _ in range(step):
                scheduler.step()

            expected_lr = base_lr * (step / warmup_steps)
            assert get_lr(opt) == pytest.approx(expected_lr, rel=1e-5)

    def test_warmup_reaches_base_lr(self, model, config):
        """LR should reach base_lr at end of warmup."""
        from optimizer import create_optimizer, create_scheduler, get_lr
        opt = create_optimizer(model, config)
        scheduler = create_scheduler(opt, config)

        base_lr = config['optimizer']['lr']
        warmup_steps = config['scheduler']['warmup_steps']

        for _ in range(warmup_steps):
            scheduler.step()

        assert get_lr(opt) == pytest.approx(base_lr, rel=1e-5)

    def test_cosine_decay_midpoint(self, model, config):
        """LR should be midway between base and min at cosine midpoint."""
        from optimizer import create_optimizer, create_scheduler, get_lr
        opt = create_optimizer(model, config)
        scheduler = create_scheduler(opt, config)

        base_lr = config['optimizer']['lr']
        min_lr = config['scheduler']['min_lr']
        warmup_steps = config['scheduler']['warmup_steps']
        max_steps = config['scheduler']['max_steps']

        # Go to midpoint of cosine phase
        midpoint = warmup_steps + (max_steps - warmup_steps) // 2
        for _ in range(midpoint):
            scheduler.step()

        # At midpoint, cosine is ~0, so LR should be ~(base + min) / 2
        expected_lr = (base_lr + min_lr) / 2
        assert get_lr(opt) == pytest.approx(expected_lr, rel=0.05)

    def test_reaches_min_lr_at_max_steps(self, model, config):
        """LR should reach min_lr at max_steps."""
        from optimizer import create_optimizer, create_scheduler, get_lr
        opt = create_optimizer(model, config)
        scheduler = create_scheduler(opt, config)

        min_lr = config['scheduler']['min_lr']
        max_steps = config['scheduler']['max_steps']

        for _ in range(max_steps):
            scheduler.step()

        assert get_lr(opt) == pytest.approx(min_lr, rel=1e-5)

    def test_min_lr_maintained_after_max_steps(self, model, config):
        """LR should stay at min_lr after max_steps."""
        from optimizer import create_optimizer, create_scheduler, get_lr
        opt = create_optimizer(model, config)
        scheduler = create_scheduler(opt, config)

        min_lr = config['scheduler']['min_lr']
        max_steps = config['scheduler']['max_steps']

        # Go past max_steps
        for _ in range(max_steps + 500):
            scheduler.step()

        assert get_lr(opt) == pytest.approx(min_lr, rel=1e-5)


class TestLoadConfig:
    """Tests for config loading."""

    def test_loads_yaml_file(self, tmp_path):
        """Should load YAML config file."""
        import yaml
        from optimizer import load_config

        config_data = {
            'optimizer': {'lr': 1e-3},
            'scheduler': {'warmup_steps': 50},
        }
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)

        loaded = load_config(str(config_path))
        assert loaded['optimizer']['lr'] == 1e-3
        assert loaded['scheduler']['warmup_steps'] == 50
