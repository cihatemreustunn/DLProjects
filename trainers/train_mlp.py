import pytorch_lightning as pl
import torch
from models.mlp import MLP
from utils.data_loader import get_mnist_loaders

class MLPModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = MLP()
        self.loss_fn = torch.nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('val_loss', loss)
        self.log('val_acc', acc)

def train():
    train_loader, val_loader = get_mnist_loaders()

    model = MLPModule()

    accelerator_type = "gpu" if torch.cuda.is_available() else "cpu"
    devices = 1 if torch.cuda.is_available() else None

    print(f"Accelerator: {accelerator_type}")

    trainer = pl.Trainer(max_epochs=5, accelerator=accelerator_type, devices=devices)
    trainer.fit(model, train_loader, val_loader)

if __name__ == "__main__":
    train()
