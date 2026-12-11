"""Download CIFAR-100 (about 169 MB from the official torchvision URL, md5-checked) into the Mini-Project 1 data folder.
It runs only with ALLOW_DOWNLOAD=1, so a missing data set never starts a download by accident.
    ALLOW_DOWNLOAD=1 python fetch_cifar100.py
"""
import os
import sys

import game
import cifar_data

if os.environ.get("ALLOW_DOWNLOAD") != "1":
    sys.exit("set ALLOW_DOWNLOAD=1 to download CIFAR-100 (about 169 MB)")
train, test = cifar_data.get_eval_datasets("cifar100", game.MP1_DATA)
print("CIFAR-100 ready: %d train and %d test images, %d classes" % (len(train), len(test), cifar_data.num_classes("cifar100")))
