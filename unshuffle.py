import torch
import torchvision
import torchvision.transforms as transforms
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import argparse
import time
import torch.nn.functional as F

IMAGE_LENGTH = 64

class CustomImageFolder(torchvision.datasets.ImageFolder):
    def __getitem__(self, index):
        try:
            path, target = self.samples[index]
            sample = self.loader(path)
            if self.transform is not None:
                sample = self.transform(sample)
            return sample, target
        except Exception as e:
            return self.__getitem__((index + 1) % len(self.samples))

def plot_images(images, title, data, noise_index=0, is_original=False):
    horizontal_flip = transforms.RandomHorizontalFlip(p=1.0)
    vertical_flip = transforms.RandomVerticalFlip(p=1.0)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    
    num_to_plot = min(4, len(images) // 3)
    for i in range(num_to_plot):
        img_start_index = i * 3
        img_data = images[img_start_index:img_start_index+3, :]
        img = torch.clip(img_data.view(3, IMAGE_LENGTH, IMAGE_LENGTH).permute(1, 2, 0), 0, 255) / 255
        axes[i].imshow(img.detach().cpu().numpy())
        axes[i].axis('off')
        
    plt.suptitle(title)
    plt.savefig(f"{title.replace(' ', '_')}.png")
    plt.close()
    
    if not is_original:
        distances = []
        imgs_temp = images[noise_index:].view(-1, 3, IMAGE_LENGTH, IMAGE_LENGTH)
        data_temp = data[noise_index:].view(-1, 3, IMAGE_LENGTH, IMAGE_LENGTH)
        for i in range(4):
            rotated_img = torch.rot90(imgs_temp, i, [2, 3])
            distances.append(torch.abs(data_temp - rotated_img).mean().item())
            distances.append(torch.abs(data_temp - horizontal_flip(rotated_img)).mean().item())
            distances.append(torch.abs(data_temp - vertical_flip(rotated_img)).mean().item())
        print(f"Reconstruction error for '{title}': {min(distances):.4f}")
        return min(distances)

def compute_average_neighbor_distance(tensor):
    if tensor.dim() != 3:
        return 0.0
    padded_tensor = F.pad(tensor.unsqueeze(0), (1, 1, 1, 1), mode='replicate').squeeze(0)
    total_difference = 0.0
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            neighbor_grid = padded_tensor[:, 1+dx:IMAGE_LENGTH+1+dx, 1+dy:IMAGE_LENGTH+1+dy]
            total_difference += torch.abs(tensor - neighbor_grid).mean()
            
    return (total_difference / 8.0).item()

def train_som(grid_size, lr, num_iterations, shuffled):
    som = shuffled.clone()
    device = shuffled.device
    
    x = torch.arange(grid_size, dtype=torch.float32, device=device)
    y = torch.arange(grid_size, dtype=torch.float32, device=device)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
    grid_points = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)
    center_distance_matrix = torch.cdist(grid_points, grid_points, p=2)
    
    initial_width = grid_size / 2.0
    final_width = 1.0
    width_decay_rate = np.exp(np.log(final_width / initial_width) / num_iterations)
    width = initial_width
    
    mixing_indices = list(range(shuffled.shape[1]))
    
    for _ in tqdm(range(num_iterations), desc="Training SOM"):
        random.shuffle(mixing_indices)
        width *= width_decay_rate
        for rand_position in mixing_indices:
            input_vector = shuffled[:, rand_position].unsqueeze(1)
            distances_to_som = torch.norm(input_vector - som, dim=0)
            bmu_index = torch.argmin(distances_to_som)
            gaussian_influence = torch.exp(-(center_distance_matrix[bmu_index]**2) / (2 * width**2))
            som += lr * gaussian_influence * (input_vector - som)
            
    return som

def main(args):
    torch.cuda.set_device(args.device_id)
    device = f'cuda:{args.device_id}'
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_LENGTH, IMAGE_LENGTH)),
        transforms.CenterCrop(IMAGE_LENGTH),
        transforms.ToTensor()
    ])
    
    try:
        print("Loading ImageNet subset...")
        train_dataset = CustomImageFolder(root='/s/b/proj/gol_bitvec/imagenet', transform=transform)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.stack_size, shuffle=True)
        data, _ = next(iter(train_loader))
    except Exception as e:
        print(f"Could not load dataset: {e}. Using random data as a fallback.")
        data = torch.rand(args.stack_size, 3, IMAGE_LENGTH, IMAGE_LENGTH)

    data = (data * 255).to(device)
    raw_data = data.view(-1, IMAGE_LENGTH * IMAGE_LENGTH)
    
    if args.num_noisy_images > 0:
        print(f"Applying {args.noise_percentage}% noise to {args.num_noisy_images} images.")
        noise_pixels = int((args.noise_percentage / 100) * (IMAGE_LENGTH * IMAGE_LENGTH))
        num_channels_to_noise = min(args.num_noisy_images * 3, len(raw_data))
        noise = torch.randint(0, 256, (num_channels_to_noise, noise_pixels), device=device, dtype=torch.float32)
        raw_data[:num_channels_to_noise, :noise_pixels] = noise
    
    random.seed(42)
    mixing = list(range(IMAGE_LENGTH * IMAGE_LENGTH))
    random.shuffle(mixing)
    shuffled = raw_data[:, mixing]
    
    plot_images(shuffled, 'Sample Images After Shuffling', raw_data, is_original=True)
    
    grid_size = IMAGE_LENGTH
    learning_rate = 0.2
    iteration_count = 400

    print('\nBegin Training...')
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()

    som_stuff = train_som(grid_size, learning_rate, iteration_count, shuffled)

    end_event.record()
    torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)

    print('Finished Training.')
    
    plot_images(som_stuff, 'Sample Images After Unshuffling', raw_data, noise_index=args.num_noisy_images * 3, is_original=False)
    
    print("\n" + "="*40)
    print("Execution Analysis")
    print(f"Total GPU training time: {elapsed_ms / 1000:.2f} seconds ({elapsed_ms / 60000:.2f} minutes)")
    print("="*40)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a single SOM experiment to unscramble images.')
    parser.add_argument('experiment_name', type=str, help='A unique name for this run.')
    parser.add_argument('--stack_size', type=int, default=100, help='Number of images to load in the batch.')
    parser.add_argument('--num_noisy_images', type=int, default=0, help='Number of images to apply noise to.')
    parser.add_argument('--noise_percentage', type=int, default=10, help='Percentage of pixels to replace with noise.')
    parser.add_argument('--device_id', type=int, default=0, help='GPU device ID to use.')
    
    args = parser.parse_args()

    with torch.no_grad():
        main(args)
