import os
import sys
sys.path.append("..")
import clip
import torch
import random
import numpy as np
from PIL import Image
import torch.nn as nn
import torch.optim as optim
from typing import Any, Tuple
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torchvision.transforms as T
from alisuretool.Tools import Tools
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize


class MyTransform(object):

    @staticmethod
    def _convert_image_to_rgb(image):
        return image.convert("RGB")

    @staticmethod
    def transform_train(size, scale=(0.8, 1.0)):
        funcs = [
            T.RandomResizedCrop(size=size, scale=scale, interpolation=InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5), MyTransform._convert_image_to_rgb, ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        ]
        return Compose(funcs)

    @staticmethod
    def transform_test(size):
        funcs = [
            Resize(size, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(size), MyTransform._convert_image_to_rgb, ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        ]
        return Compose(funcs)


class MyImageNet10(Dataset):

    def __init__(self, root, num_shots, split, transform):
        self.num_classes = 10
        self.template = ["a photo of {}."]

        self.labels_and_classnames = {
            0: "cat", 1: "retriever", 2: "dog", 3: "truck", 4: "ambulance",
            5: "bus", 6: "airplane", 7: "car", 8: "banana", 9: "strawberry"
        }

        self.root = root
        self.num_shots = num_shots
        self.split = split
        self.transform = transform

        self.samples = self._make_dataset()

    def _make_dataset(self):
        samples = []
        for cls_name in self.labels_and_classnames:
            cls_dir = os.path.join(self.root, self.split, f"{cls_name}")
            all_imgs = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)]
            all_imgs.sort()
            selected = all_imgs[: self.num_shots] if self.split == "train" else all_imgs
            label = cls_name
            samples.extend([(p, label) for p in selected])
        return samples

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        img_path, target = self.samples[index]
        img = Image.open(img_path)

        img = self.transform(img)
        return img, target

    def __len__(self) -> int:
        return len(self.samples)



class CLIPAdapter(nn.Module):

    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model
        feat_dim = clip_model.visual.output_dim

        # 过拟合缩小adapter
        self.adapter = nn.Linear(feat_dim, feat_dim).half()
        # self.adapter = nn.Sequential(
        #     nn.Linear(feat_dim, 32),
        #     nn.ReLU(),
        #     nn.Linear(32, feat_dim)
        # ).half()

    def forward(self, images, normed_text_feats):
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)

        image_features = self.adapter(image_features)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)

        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ normed_text_feats
        return logits

    def forward_zero_shot(self, images, normed_text_feats):
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)

        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ normed_text_feats
        return logits

    def forward_clip_image_features(self, images):
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        return image_features

    def forward_clip_adapter_image_features(self, images):
        with torch.no_grad():
            feats = self.clip_model.encode_image(images)
        feats = self.adapter(feats)
        feats = feats / feats.norm(dim=1, keepdim=True)
        return feats



class Runner(object):

    def __init__(self, shot=2, batch_size=8, lr=1e-4, num_epochs=20, data_root="./ImageNet10"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.data_root = data_root
        self.shot = shot
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.lr = lr

        self.seed = 42
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.clip_model, preprocess = clip.load("ViT-B/32", device=self.device, download_root="./checkpoint")
        self.clip_model.eval()

        # Freeze CLIP parameters
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.train_set = MyImageNet10(self.data_root, self.shot, 'train', MyTransform.transform_train(224))
        self.test_set = MyImageNet10(self.data_root, self.shot, 'val', MyTransform.transform_test(224))
        self.train_loader = DataLoader(self.train_set, self.batch_size, num_workers=8, shuffle=True)
        self.test_loader = DataLoader(self.test_set, batch_size=self.batch_size, num_workers=8, shuffle=False)

        self.normed_text_feats = self.clip_normed_text_features(
            self.train_set.labels_and_classnames.values(),
            self.train_set.template,
            self.clip_model
        )
        self.model = CLIPAdapter(self.clip_model).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, eps=1e-4)

        self.train_loss_history = []
        self.test_loss_history = []

    @staticmethod
    def clip_normed_text_features(classnames, template, clip_model):
        with torch.no_grad():
            clip_weights = []
            for classname in classnames:
                texts = [t.format(classname) for t in template]
                texts = clip.tokenize(texts).cuda()

                class_embeddings = clip_model.encode_text(texts)
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)

                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                clip_weights.append(class_embedding)

            clip_weights = torch.stack(clip_weights, dim=1).cuda()
        return clip_weights


    def train_one_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images = images.to(self.device).half()
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images, self.normed_text_feats)
            loss = self.criterion(logits, labels)

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc, correct, total


    def eval_model(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device).half()
                labels = labels.to(self.device)

                logits = self.model(images, self.normed_text_feats)
                loss = self.criterion(logits, labels)

                running_loss += loss.item() * images.size(0)
                _, preds = torch.max(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc, correct, total


    def main_1_zero_shot_eval(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model.forward_zero_shot(images, self.normed_text_feats)
                loss = self.criterion(logits, labels)

                running_loss += loss.item() * images.size(0)
                _, preds = torch.max(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = running_loss / total
        acc = correct / total
        Tools.print(f"Zero Shot Loss: {avg_loss:.4f} Acc: {acc:.4f} ({correct}/{total})")
        return avg_loss, acc


    def main_2_zero_shot_tsne_vis(self):
        self.model.eval()
        all_image_features = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                feats = self.model.forward_clip_image_features(images)

                all_image_features.append(feats.cpu())
                all_labels.append(labels)

        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_normed_image_features = torch.cat(all_image_features, dim=0).numpy()

        tsne = TSNE(n_components=2, perplexity=5, init='pca')
        all_2d_embedding = tsne.fit_transform(all_normed_image_features)

        plt.figure(figsize=(8, 8))
        for c in range(10):
            idx = np.where(all_labels == c)[0]
            plt.scatter(
                all_2d_embedding[idx, 0],
                all_2d_embedding[idx, 1],
                label=str(c),
                s=10
            )
        plt.legend()
        plt.title("The feature embeddings of CLIP (t-SNE)")
        # plt.show()
        plt.savefig("tsne_zero_shot.png", dpi=300)
        plt.close()


    def main_3_train_and_eval(self):
        self.train_acc_history = []
        self.test_acc_history = []

        for epoch in range(self.num_epochs):
            train_loss, train_acc, train_correct, train_total = self.train_one_epoch()
            test_loss, test_acc, test_correct, test_total = self.eval_model()

            self.train_loss_history.append(train_loss)
            self.test_loss_history.append(test_loss)
            self.train_acc_history.append(train_acc)
            self.test_acc_history.append(test_acc)

            Tools.print(
                f"Epoch [{epoch}/{self.num_epochs}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}  ({train_correct}/{train_total})| "
                f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f} ({test_correct}/{test_total})"
            )

        # loss曲线
        plt.figure(figsize=(8, 5))
        plt.plot(self.train_loss_history, label="Train Loss")
        plt.plot(self.test_loss_history, label="Test Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training & Testing Loss Curve")
        plt.legend()
        plt.grid(True)
        plt.savefig("loss_curve.png", dpi=300)
        plt.show()

        # acc曲线
        plt.figure(figsize=(8, 5))
        plt.plot(self.train_acc_history, label="Train Accuracy")
        plt.plot(self.test_acc_history, label="Test Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training & Testing Accuracy Curve")
        plt.legend()
        plt.grid(True)
        plt.savefig("accuracy_curve.png", dpi=300)
        plt.show()


    def main_4_eval_tsne_vis(self):
        self.model.eval()
        all_image_features = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device).half()
                feats = self.model.forward_clip_adapter_image_features(images)

                all_image_features.append(feats.cpu())
                all_labels.append(labels)

        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_normed_image_features = torch.cat(all_image_features, dim=0).numpy()

        tsne = TSNE(n_components=2, perplexity=5, init='pca')
        all_2d_embedding = tsne.fit_transform(all_normed_image_features)

        plt.figure(figsize=(8, 8))
        for c in range(10):
            idx = np.where(all_labels == c)[0]
            plt.scatter(
                all_2d_embedding[idx, 0],
                all_2d_embedding[idx, 1],
                label=str(c),
                s=10
            )
        plt.legend()
        plt.title("The feature embeddings of CLIP after Adapter (t-SNE)")
        # plt.show()
        plt.savefig("tsne_adapter.png", dpi=300)
        plt.close()



if __name__ == '__main__':
    runner = Runner(shot=16, batch_size=2, lr=1e-3,
                    num_epochs=20, data_root="./ImageNet10")

    runner.main_1_zero_shot_eval()

    runner.main_2_zero_shot_tsne_vis()

    runner.main_3_train_and_eval()

    runner.main_4_eval_tsne_vis()
