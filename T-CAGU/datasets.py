import numpy
import numpy as np
import torch.utils.data
import scipy.io as sio
import torchvision.transforms as transforms
from scipy.constants import alpha


class TrainData(torch.utils.data.Dataset):
    def __init__(self, img, target, transform=None, target_transform=None):
        self.img = img.float()
        self.target = target.float()
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        img, target = self.img[index], self.target[index]
        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.img)


class Data:
    def __init__(self, dataset, device):
        super(Data, self).__init__()
        data_path = "/root/autodl-tmp/class/class/T-CAGU/data/samson_dataset.mat"
        if dataset == "samson":
            self.P, self.L, self.col = 3, 156, 95
        elif dataset == "jasper":
            self.P, self.L, self.col = 4, 198, 100
        elif dataset == "urban":
            self.P, self.L, self.col = 5, 162, 307
        elif dataset == "apex":
            self.P, self.L, self.col = 4, 258, 110

        DaTa = sio.loadmat(data_path)
        # data = numpy.array(data)
        self.Y = torch.from_numpy(DaTa["Y"].T).to(device)
        self.A = torch.from_numpy(DaTa["A"].T).to(device)
        self.M = torch.from_numpy(DaTa["M"])

        # two network initial mode
        INIT_MODE = 1
        if INIT_MODE == 1:
            # # The M1 is sent to the main network for learning after being preprocessed by the HSU network
            pre_em = sio.loadmat(
                "/root/autodl-tmp/class/class/T-CAGU/data/pre_unmixed_samson_em.mat"
            )
            self.M1 = torch.from_numpy(pre_em["pre_unmixed_em"])
        else:
            # overlap of noise and real endmembers
            mean = 0
            std_dev = 0.2
            alpha = 0.1 * DaTa["M"].max()  # ratio of the max value,10%noise is added
            noise = np.random.normal(mean, std_dev, DaTa["M"].shape)
            init_value = (1 - alpha) * DaTa["M"] + alpha * noise
            self.M1 = torch.from_numpy(init_value)

    def get(self, typ):
        if typ == "hs_img":
            return self.Y.float()
        elif typ == "abd_map":
            return self.A.float()
        elif typ == "end_mem":
            return self.M
        elif typ == "init_weight":
            return self.M1

    def get_loader(self, batch_size=1):
        train_dataset = TrainData(
            img=self.Y, target=self.A, transform=transforms.Compose([])
        )
        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset, batch_size=batch_size, shuffle=False
        )
        return train_loader
