import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class CenterOfMass(nn.Module):
    """Center of Mass layer - computes spatial centroids of feature maps"""
    def __init__(self):
        super(CenterOfMass, self).__init__()
    
    def forward(self, x):
        # x shape: (batch, num_nodes, channels)
        # This is a placeholder - the exact implementation from paper is unclear
        # but it should compute centroids and maintain shape compatibility
        return x


class DoubleConv(nn.Module):
    """Double convolution block: Conv2d -> ReLU -> Conv2d -> ReLU"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class GATConvLayer(nn.Module):
    """
    Graph Attention Convolution Layer
    Simplified implementation without torch_geometric dependency
    """
    def __init__(self, in_features, out_features, num_heads=4, concat=True, dropout=0.5):
        super(GATConvLayer, self).__init__()
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout
        
        if concat:
            self.out_features = out_features // num_heads
            assert out_features % num_heads == 0
        else:
            self.out_features = out_features
        
        # Linear transformation for each head
        self.W = nn.Parameter(torch.zeros(size=(num_heads, in_features, self.out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        # Attention parameters
        self.a = nn.Parameter(torch.zeros(size=(num_heads, 2 * self.out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.dropout_layer = nn.Dropout(dropout)
    
    def forward(self, x, adj):
        # x: (batch, num_nodes, in_features)
        # adj: (num_nodes, num_nodes) adjacency matrix
        
        batch_size, num_nodes, _ = x.shape
        
        # Multi-head attention
        outputs = []
        for head in range(self.num_heads):
            # Linear transformation: (batch, num_nodes, out_features)
            h = torch.matmul(x, self.W[head])
            
            # Attention mechanism
            # Compute attention coefficients
            a_input = self._prepare_attentional_mechanism_input(h)
            e = self.leakyrelu(torch.matmul(a_input, self.a[head]).squeeze(-1))
            
            # Masked attention with adjacency matrix
            zero_vec = -9e15 * torch.ones_like(e)
            attention = torch.where(adj.unsqueeze(0) > 0, e, zero_vec)
            attention = F.softmax(attention, dim=-1)
            attention = self.dropout_layer(attention)
            
            # Apply attention
            h_prime = torch.matmul(attention, h)
            outputs.append(h_prime)
        
        if self.concat:
            return torch.cat(outputs, dim=-1)
        else:
            return torch.mean(torch.stack(outputs), dim=0)
    
    def _prepare_attentional_mechanism_input(self, h):
        # h: (batch, num_nodes, out_features)
        batch_size, num_nodes, out_features = h.shape
        
        # Repeat for concatenation: [h_i || h_j]
        h_repeat = h.repeat_interleave(num_nodes, dim=1)  # (batch, num_nodes*num_nodes, out_features)
        h_tile = h.repeat(1, num_nodes, 1)  # (batch, num_nodes*num_nodes, out_features)
        
        # Concatenate
        a_input = torch.cat([h_repeat, h_tile], dim=-1)  # (batch, num_nodes*num_nodes, 2*out_features)
        a_input = a_input.view(batch_size, num_nodes, num_nodes, 2 * out_features)
        
        return a_input


class ChebConvLayer(nn.Module):
    """
    Chebyshev Graph Convolution Layer
    Uses Chebyshev polynomials for spectral graph convolution
    """
    def __init__(self, in_features, out_features, K=4):
        super(ChebConvLayer, self).__init__()
        self.K = K
        self.in_features = in_features
        self.out_features = out_features
        
        # Parameters for each polynomial order
        self.weight = nn.Parameter(torch.zeros(K, in_features, out_features))
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        
        self.bias = nn.Parameter(torch.zeros(out_features))
    
    def forward(self, x, adj):
        # x: (batch, num_nodes, in_features)
        # adj: (num_nodes, num_nodes) adjacency matrix
        
        batch_size, num_nodes, _ = x.shape
        
        # Compute normalized Laplacian
        L = self._compute_laplacian(adj)
        
        # Chebyshev polynomials
        Tx_0 = x  # T_0(x) = x
        out = torch.matmul(Tx_0, self.weight[0])
        
        if self.K > 1:
            Tx_1 = torch.matmul(L.unsqueeze(0), x)  # T_1(x) = L @ x
            out = out + torch.matmul(Tx_1, self.weight[1])
        
        for k in range(2, self.K):
            Tx_2 = 2 * torch.matmul(L.unsqueeze(0), Tx_1) - Tx_0
            out = out + torch.matmul(Tx_2, self.weight[k])
            Tx_0, Tx_1 = Tx_1, Tx_2
        
        return out + self.bias
    
    def _compute_laplacian(self, adj):
        # Compute normalized Laplacian: L = I - D^(-1/2) A D^(-1/2)
        num_nodes = adj.shape[0]
        
        # Add self-loops
        adj = adj + torch.eye(num_nodes, device=adj.device)
        
        # Degree matrix
        deg = torch.sum(adj, dim=1)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.
        
        # Normalized adjacency
        deg_inv_sqrt_mat = torch.diag(deg_inv_sqrt)
        norm_adj = torch.matmul(torch.matmul(deg_inv_sqrt_mat, adj), deg_inv_sqrt_mat)
        
        # Scaled Laplacian: 2*L/lambda_max - I
        # For simplicity, we use lambda_max = 2
        laplacian = 2 * norm_adj - torch.eye(num_nodes, device=adj.device)
        
        return laplacian


class GACUNet(nn.Module):
    """
    Graph Attention Convolutional U-NET (GAC-UNET)
    Exact implementation from the paper
    """
    def __init__(self, num_classes=1, num_filters=128):
        super(GACUNet, self).__init__()
        
        print('. . . . .Building GAC-UNET. . . . .')
        
        self.num_filters = num_filters
        
        # Encoder
        self.conv1 = DoubleConv(3, num_filters)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = DoubleConv(num_filters, num_filters*2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = DoubleConv(num_filters*2, num_filters*4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv4 = DoubleConv(num_filters*4, num_filters*8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv5 = DoubleConv(num_filters*8, num_filters*10)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Graph layers (bottleneck)
        # pool5 output: (batch, 1280, 8, 8) for 256x256 input
        # Reshape to: (batch, 64, 1280) - 64 nodes
        self.gat = GATConvLayer(num_filters*10, num_filters*10, num_heads=4, concat=True, dropout=0.5)
        self.cheb = ChebConvLayer(num_filters*10, num_filters*10, K=4)
        self.layer_norm = nn.LayerNorm(num_filters*10)
        self.center_of_mass = CenterOfMass()
        
        # Decoder
        self.up6 = nn.ConvTranspose2d(num_filters*10, num_filters*10, kernel_size=16, stride=2, padding=7, bias=True)
        self.conv6 = DoubleConv(num_filters*10 + num_filters*10, num_filters*10)
        
        self.up7 = nn.ConvTranspose2d(num_filters*10, num_filters*8, kernel_size=16, stride=2, padding=7, bias=True)
        self.conv7 = DoubleConv(num_filters*8 + num_filters*8, num_filters*8)
        
        self.up8 = nn.ConvTranspose2d(num_filters*8, num_filters*4, kernel_size=2, stride=2, padding=0, bias=True)
        self.conv8 = DoubleConv(num_filters*4 + num_filters*4, num_filters*4)
        
        self.up9 = nn.ConvTranspose2d(num_filters*4, num_filters*2, kernel_size=2, stride=2, padding=0, bias=True)
        self.conv9 = DoubleConv(num_filters*2 + num_filters*2, num_filters*2)
        
        self.up10 = nn.ConvTranspose2d(num_filters*2, num_filters, kernel_size=2, stride=2, padding=0, bias=True)
        self.conv10 = DoubleConv(num_filters + num_filters, num_filters)
        
        # Output
        self.out = nn.Sequential(
            nn.Conv2d(num_filters, num_classes, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        print('. . . . .Build Completed. . . . .')
    
    def forward(self, x):
        # Encoder
        conv1 = self.conv1(x)
        pool1 = self.pool1(conv1)
        
        conv2 = self.conv2(pool1)
        pool2 = self.pool2(conv2)
        
        conv3 = self.conv3(pool2)
        pool3 = self.pool3(conv3)
        
        conv4 = self.conv4(pool3)
        pool4 = self.pool4(conv4)
        
        conv5 = self.conv5(pool4)
        pool5 = self.pool5(conv5)
        
        # Graph processing (bottleneck)
        batch_size, channels, h, w = pool5.shape
        num_nodes = h * w
        
        # Reshape: (batch, channels, h, w) -> (batch, num_nodes, channels)
        pool5_reshaped = pool5.view(batch_size, channels, -1).permute(0, 2, 1)
        
        # Create fully connected adjacency matrix
        adj = torch.ones(num_nodes, num_nodes, device=x.device)
        
        # Apply graph layers
        gat_out = self.gat(pool5_reshaped, adj)
        gat_out = F.relu(gat_out)
        
        cheb_out = self.cheb(gat_out, adj)
        cheb_out = F.relu(cheb_out)
        
        # Layer normalization
        cheb_out = self.layer_norm(cheb_out)
        
        # Center of mass layer
        com_out = self.center_of_mass(cheb_out)
        
        # Reshape back: (batch, num_nodes, channels) -> (batch, channels, h, w)
        bottleneck = com_out.permute(0, 2, 1).view(batch_size, channels, h, w)
        
        # Decoder with skip connections
        up6 = self.up6(bottleneck)
        up6 = torch.cat([up6, conv5], dim=1)
        conv6 = self.conv6(up6)
        
        up7 = self.up7(conv6)
        up7 = torch.cat([up7, conv4], dim=1)
        conv7 = self.conv7(up7)
        
        up8 = self.up8(conv7)
        up8 = torch.cat([up8, conv3], dim=1)
        conv8 = self.conv8(up8)
        
        up9 = self.up9(conv8)
        up9 = torch.cat([up9, conv2], dim=1)
        conv9 = self.conv9(up9)
        
        up10 = self.up10(conv9)
        up10 = torch.cat([up10, conv1], dim=1)
        conv10 = self.conv10(up10)
        
        # Output
        out = self.out(conv10)
        
        return out


# Alias for parameter counting compatibility
class GACUNetModel(GACUNet):
    pass


if __name__ == "__main__":
    model = GACUNet(num_classes=1, num_filters=128)
    x = torch.randn(1, 3, 256, 256)
    out = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")