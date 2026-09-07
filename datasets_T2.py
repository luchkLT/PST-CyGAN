import glob
import random
import os

from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
class ImageDataset(Dataset):
    def __init__(self, root, transform=None, unaligned=False, mode='train'):
        self.transform = transforms.Compose(transform)
        self.unaligned = unaligned

        self.files_A = sorted(glob.glob(os.path.join(root, '%s/A' % mode) + '/*.*'))
        self.files_B = sorted(glob.glob(os.path.join(root, '%s/B' % mode) + '/*.*'))
        self.files_C = sorted(glob.glob(os.path.join(root, '%s/Prostate_A' % mode) + '/*.*'))
        self.files_D = sorted(glob.glob(os.path.join(root, '%s/Prostate_B' % mode) + '/*.*'))
    def __getitem__(self, index):
        # Load image A and its path
        image_A_path = self.files_A[index % len(self.files_A)]
        item_A = self.transform(Image.open(image_A_path))

        transforms_ = transforms.ToTensor()
        image_C_path = self.files_C[index % len(self.files_C)]
        item_C = transforms_(Image.open(image_C_path))

        # Load image B and its path
        if self.unaligned:
            image_B_path = self.files_B[random.randint(0, len(self.files_B) - 1)]
        else:
            image_B_path = self.files_B[index % len(self.files_B)]
        item_B = self.transform(Image.open(image_B_path))

        image_D_path = self.files_D[index % len(self.files_D)]
        item_D = transforms_(Image.open(image_D_path))

        # Return the transformed images and their paths
        return {'A': item_A, 'B': item_B, 'Prostate_A': item_C, 'Prostate_B': item_D, 'A_paths': image_A_path, 'B_paths': image_B_path}

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))

class ImageDataset_test(Dataset):
    def __init__(self, root, transform=None, unaligned=False, mode='test'):
        self.transform = transforms.Compose(transform)
        self.unaligned = unaligned

        self.files_A = sorted(glob.glob(os.path.join(root, '%s/A' % mode) + '/*.*'))
        # self.files_B = sorted(glob.glob(os.path.join(root, '%s/B' % mode) + '/*.*'))
        self.files_C = sorted(glob.glob(os.path.join(root, '%s/Prostate_A' % mode) + '/*.*'))
        # self.files_D = sorted(glob.glob(os.path.join(root, '%s/Prostate_B' % mode) + '/*.*'))
    def __getitem__(self, index):
        # Load image A and its path
        image_A_path = self.files_A[index % len(self.files_A)]
        item_A = self.transform(Image.open(image_A_path))

        transforms_ = transforms.ToTensor()
        image_C_path = self.files_C[index % len(self.files_C)]
        item_C = transforms_(Image.open(image_C_path))

        # Load image B and its path
        # if self.unaligned:
        #     image_B_path = self.files_B[random.randint(0, len(self.files_B) - 1)]
        # else:
        #     image_B_path = self.files_B[index % len(self.files_B)]
        # item_B = self.transform(Image.open(image_B_path))

        # image_D_path = self.files_D[index % len(self.files_D)]
        # item_D = transforms_(Image.open(image_D_path))

        # Return the transformed images and their paths
        return {'A': item_A, 'Prostate_A': item_C, 'A_paths': image_A_path}

    def __len__(self):
        return max(len(self.files_A), len(self.files_A))
class ImageDataset_val(Dataset):
    def __init__(self, root, transform=None, unaligned=False, mode='val'):
        self.transform = transforms.Compose(transform)
        self.unaligned = unaligned

        self.files_A = sorted(glob.glob(os.path.join(root, '%s/A' % mode) + '/*.*'))
        # self.files_B = sorted(glob.glob(os.path.join(root, '%s/B' % mode) + '/*.*'))
        self.files_C = sorted(glob.glob(os.path.join(root, '%s/Prostate_A' % mode) + '/*.*'))
        # self.files_D = sorted(glob.glob(os.path.join(root, '%s/Prostate_B' % mode) + '/*.*'))
    def __getitem__(self, index):
        # Load image A and its path
        image_A_path = self.files_A[index % len(self.files_A)]
        item_A = self.transform(Image.open(image_A_path))

        transforms_ = transforms.ToTensor()
        image_C_path = self.files_C[index % len(self.files_C)]
        item_C = transforms_(Image.open(image_C_path))

        # Load image B and its path
        # if self.unaligned:
        #     image_B_path = self.files_B[random.randint(0, len(self.files_B) - 1)]
        # else:
        #     image_B_path = self.files_B[index % len(self.files_B)]
        # item_B = self.transform(Image.open(image_B_path))

        # image_D_path = self.files_D[index % len(self.files_D)]
        # item_D = transforms_(Image.open(image_D_path))

        # Return the transformed images and their paths
        return {'A': item_A, 'Prostate_A': item_C, 'A_paths': image_A_path}

    def __len__(self):
        return max(len(self.files_A), len(self.files_A))