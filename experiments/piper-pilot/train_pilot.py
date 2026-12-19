"""Small warm-start experiment, not a production voice-training schedule.

Requires piper-tts 1.9.2 training dependencies and its compiled monotonic_align extension.
Run in the pilot directory containing base.ckpt and corpus/{train,heldout}.
"""
import argparse
import hashlib
import logging
from pathlib import Path

import lightning as L
import torch
from piper_tts.train.checkpoint import allow_checkpoint_paths
from piper_tts.train.vits.dataset import VitsDataModule
from piper_tts.train.vits.lightning import VitsModel

BASE_SHA256 = 'c26bd0d6a83e397f7db8a5e20cffd2c13389c362cc40b7d5e2dea21b65b6d1dc'


class Milestones(L.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch == 8 or epoch == trainer.max_epochs:
            trainer.save_checkpoint(f'checkpoints/puck-{epoch:03}.ckpt', weights_only=True)
        print(f'epoch={epoch} steps={trainer.global_step}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=48)
    a = p.parse_args()
    if a.epochs < 1:
        p.error('--epochs must be positive')
    logging.basicConfig(level=logging.INFO)
    L.seed_everything(1701, workers=True)
    with open('base.ckpt', 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != BASE_SHA256:
            raise ValueError('Expected pinned Bryce medium training checkpoint')
    allow_checkpoint_paths()
    base = torch.load('base.ckpt', map_location='cpu', weights_only=True, mmap=True)
    batch_size = 8
    model = VitsModel(batch_size=batch_size, sample_rate=22050, num_symbols=256, num_speakers=1,
                      learning_rate=8e-5, learning_rate_d=4e-5, mos_metric=None,
                      lr_final_ratio=0.2)
    # Training parameters, not optimizer history/epoch from the source run.
    model.load_state_dict(base['state_dict'], strict=True)
    del base
    dm = VitsDataModule(voice_name='puck-pilot', audio_dir=Path('corpus/train'),
                        csv_path=Path('corpus/train/metadata.csv'), cache_dir=Path('features'),
                        espeak_voice='en-us', config_path=Path('puck.onnx.json'), batch_size=batch_size,
                        validation_split=0.0, num_test_examples=0, num_workers=1, trim_silence=False)
    Path('checkpoints').mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    trainer = L.Trainer(accelerator='gpu', devices=1, max_epochs=a.epochs, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, num_sanity_val_steps=0,
                        limit_val_batches=0, callbacks=[Milestones()])
    trainer.fit(model, datamodule=dm)


if __name__ == '__main__':
    main()
