import torch
import torchvision
import torchvision.transforms as transforms
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
import numpy as np
from CustomDataset import CustomDataset
import torch.nn.functional as F

def plot_images(images,args = None,og=False):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    if og:
        for i, img in enumerate(range(3, 15, 3)):
            row = i // 2
            col = i % 2
            img = images[-(img+3):-img, :]  # Convert tensor to numpy array for plotting
            img = torch.clip(img.view(3, args.resolution , args.resolution ).transpose(0, -1).transpose(0, 1), 0, 255) / 255
            axes[row, col].imshow(img.detach().cpu().numpy())
            axes[row, col].axis('off')
        plt.suptitle(args.title+' but the original')
        plt.savefig(f'{args.title}_og.png')
        plt.close()
        return
    for i, img in enumerate(range(3, 15, 3)):
        row = i // 2
        col = i % 2
        img = images[-(img+3):-img, :]  # Convert tensor to numpy array for plotting
        img = torch.clip(img.view(3, args.x, args.y).transpose(0, -1).transpose(0, 1), 0, 255) / 255
        axes[row, col].imshow(img.detach().cpu().numpy())
        axes[row, col].axis('off')
    plt.suptitle(args.title)
    plt.savefig(f'{args.title}.png')
    plt.close()

def train_som(args, lr, num_iterations, shuffled,raw_data):
    

    x = torch.arange(args.x, dtype=torch.float32)
    y = torch.arange(args.y, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
    grid_points = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)
    center_distance_matrix = torch.cdist(grid_points, grid_points, p=2)
    center_distance_matrix = (center_distance_matrix / center_distance_matrix.max() ).cuda() * 10
    som = torch.rand([600,args.x*args.y]).cuda()*255
    distances = []
    mixing = [i for i in range(args.resolution * args.resolution)]
    # Training loop
    for i in range(1, 1+1):
        alpha = np.exp(np.log(10/0.1)/num_iterations)
        width = 10/i
        for idx in tqdm(range(num_iterations)):
            random.shuffle(mixing)
            width = width / alpha
            for rand_position in mixing:
                # pick a random position
                center_star = torch.argmin(torch.norm(shuffled[:, rand_position, None] - som, dim=0))
                beta = torch.exp(-(center_distance_matrix[center_star]**2) / (width**2))
                som = som + lr * beta * (shuffled[:, rand_position, None] - som)
    distances.append(plot_images(som,args=args))
    return som
    
    
def main(args):
    transform = transforms.Compose([
        transforms.RandomCrop(args.resolution),
        transforms.ToTensor()
    ])
    # Set a random seed for reproducibility
    random_seed = 42
    random.seed(random_seed)
    torch.manual_seed(random_seed)

    # Custom dataset to skip small images
    class CustomImageFolder(torchvision.datasets.ImageFolder):
        def __getitem__(self, index):
            path, target = self.samples[index]
            sample = self.loader(path)
            if sample.size[0] < args.resolution or sample.size[1] < args.resolution:
                return self.__getitem__((index + 1) % len(self.samples))
            if self.transform is not None:
                sample = self.transform(sample)
            return sample, target

    train_dataset = CustomImageFolder(
        root='/s/b/proj/gol_bitvec/imagenet',
        transform=transform
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=200, shuffle=True)
    
    images = label = 0
    for sample in train_loader:
        data = sample[0] * 255
        label = sample[1]
        break
    
    # Plot the unshuffled images
    #plot_images(torch.flatten(images, start_dim=-2, end_dim=-1).view(-1, args.resolution * args.resolution), "OG Images")

    # Set a random seed for reproducibility
    random_seed = 42
    random.seed(random_seed)
    torch.manual_seed(random_seed)
   
    # Generate a random permutation of pixel indices
    mixing = [i for i in range(args.resolution * args.resolution)]
    random.shuffle(mixing)
    
    # Plot the shuffled images
    raw_data = torch.flatten(data, start_dim=-2, end_dim=-1).view(-1, args.resolution * args.resolution)
    plot_images(raw_data,args,og = True)
    shuffled = raw_data[:,mixing]

    # Initialize self-organizing map
    learning_rate = 0.2  # epsilon
    iteration_count = 400
    # Train SOM
    som_stuff = train_som(args, learning_rate, iteration_count, shuffled.cuda(),raw_data)

    plot_images(som_stuff,args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process some parameters.')
    parser.add_argument('resolution', type=int, help='An integer parameter')
    parser.add_argument('x', type=int, help='An integer parameter')
    parser.add_argument('y', type=int, help='An integer parameter')
    parser.add_argument('title', type=str, help='A string parameter')
    parser.add_argument('gpu', type=int, help='GPU device number')  
    
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    
    with torch.no_grad():
        main(args)
