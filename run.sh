#!/bin/bash

export WANDB_MODE=offline

python exp_launcher.py include=conf_experiment/ec_mjx.yaml
python exp_launcher.py include=conf_experiment/dense_snn_mjx.yaml
python exp_launcher.py include=conf_experiment/rnn_mjx.yaml
