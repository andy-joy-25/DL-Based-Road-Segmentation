import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from utils.eval import test_fn
from utils.metrics import metrics


def kaiming_init(m):
    """
    Kaiming He initialization for convolutional and linear layers.
    Args:
        m (torch.nn.Module): Module to initialize.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def train_fn(model, scheduler, train_loader, criterion, optimizer, epoch, device):
    """
    Train model for one epoch.
    Args:
        model (torch.nn.Module): Model to train.
        train_loader (torch.utils.data.DataLoader): Training data loader.
        criterion (torch.nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        epoch (int): Epochs to train.
        device (str): Device to use.
    Returns:
        loss_history (list): Training loss history.
        accuracy_history (list): Training accuracy history.
        lr_history (list): Learning rate history.
        f1_history (list): Training F1 history.
    """
    model.train()

    # Initialize history variables
    loss_history = []
    accuracy_history = []
    lr_history = []
    f1_history = []

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Loss and gradient step
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        # Update learning rate
        if scheduler:
            scheduler.step()

        # Calculate metrics
        pred = (outputs.sigmoid() > 0.5).to(torch.int8)
        acc, precision, recall, f1, iou, dice = metrics(pred, targets)
        loss_float = loss.item()

        # Save metrics
        loss_history.append(loss_float)
        accuracy_history.append(acc)
        f1_history.append(f1)

        if scheduler:
            last_lr = scheduler.get_last_lr()[0]
        else:
            # to make sure this doesnt interfer with training,
            # in case we use an optimizer where this doesnt exist
            try:
                last_lr = optimizer.param_groups[-1]["lr"]
            except:
                last_lr = 0

        lr_history.append(last_lr)

        # Print metrics
        if batch_idx % (len(train_loader.dataset) // len(inputs) // 5) == 0:
            print(
                f"Train Epoch: {epoch}-{batch_idx:03d} "
                f"batch_loss={loss_float:0.2e} "
                f"batch_acc={acc:0.3f} "
                f"batch_f1={f1:0.3f} "
                f"lr={last_lr:0.3e} "
            )

    return loss_history, accuracy_history, lr_history, f1_history


def run_training(
    model,
    num_epochs,
    criterion,
    optimizer,
    train_loader,
    val_loader,
    scheduler=None,
    device="cuda",
    train_fn=train_fn,
    validate_fn=test_fn,
):
    """
    Main training function.

    Args:
        model (torch.nn.Module): Model to train.
        train_loader (torch.utils.data.DataLoader): Training data loader.
        criterion (torch.nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        epoch (int): Epochs to train.
        device (str): Device to use.
        train_fn (function): Training function.
        validate_fn (function): Validation function.
    Returns:
        best_val_acc (float): Best validation accuracy.
        best_val_f1 (float): Best validation F1 score.
        best_model_weights (dict): Best model weights.
    """
    model = model.to(device=device)
    model.train()

    # Initialize variables
    best_model_weights = None
    best_val_acc = 0.0
    best_val_f1 = 0.0
    val_f1 = 0.0

    lr_history = []
    train_loss_history = []
    train_acc_history = []
    val_loss_history = []
    val_acc_history = []
    train_f1_history = []
    val_f1_history = []

    # Train model
    for epoch in range(1, num_epochs + 1):
        # Perform one epoch of training
        train_loss, train_acc, lrs, train_f1 = train_fn(
            model, scheduler, train_loader, criterion, optimizer, epoch, device
        )
        train_loss_history.extend(train_loss)
        train_acc_history.extend(train_acc)
        train_f1_history.extend(train_f1)
        lr_history.extend(lrs)

        # Perform one epoch of validation
        val_loss, val_acc, val_f1 = validate_fn(model, criterion, val_loader, device)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)
        val_f1_history.append(val_f1)

        # Save best model
        if val_f1 > best_val_f1:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_model_weights = deepcopy(model.state_dict())

    # Plot training curves
    n_train = len(train_acc_history)
    t_train = num_epochs * np.arange(n_train) / n_train
    t_val = np.arange(1, num_epochs + 1)

    plt.figure(figsize=(6.4 * 3, 4.8))
    plt.subplot(1, 4, 1)
    plt.plot(t_train, train_acc_history, label="Train")
    plt.plot(t_val, val_acc_history, label="Val")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.subplot(1, 4, 2)
    plt.plot(t_train, train_f1_history, label="Train")
    plt.plot(t_val, val_f1_history, label="Val")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("F1-Score")

    plt.subplot(1, 4, 3)
    plt.plot(t_train, train_loss_history, label="Train")
    plt.plot(t_val, val_loss_history, label="Val")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 4, 4)
    plt.plot(t_train, lr_history)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")

    return best_val_acc, best_val_f1, best_model_weights
