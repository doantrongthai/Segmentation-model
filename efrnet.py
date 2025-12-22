import torch
import torch.nn as nn
import torch.nn.functional as F

__author__ = "Eduardo Romera, Converted to PyTorch"


class DownsamplerBlock(nn.Module):
    """
    Downsampling block that combines strided convolution with max pooling
    """
    def __init__(self, in_channels, out_channels, dropout_prob=0.0, use_prelu=False):
        super(DownsamplerBlock, self).__init__()
        
        # Main branch: strided convolution
        self.conv = nn.Conv2d(in_channels, out_channels - in_channels, 
                             kernel_size=3, stride=2, padding=1, bias=True)
        
        # Other branch: max pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Batch norm after concatenation
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3)
        
        # Activation
        self.act = nn.PReLU(out_channels) if use_prelu else nn.ReLU(inplace=True)
        
        # Dropout
        self.dropout = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else None
    
    def forward(self, x):
        # Main branch
        output_conv = self.conv(x)
        
        # Other branch
        output_pool = self.pool(x)
        
        # Concatenate
        output = torch.cat([output_conv, output_pool], dim=1)
        
        # Batch norm
        output = self.bn(output)
        
        # Dropout
        if self.dropout is not None:
            output = self.dropout(output)
        
        # Activation
        output = self.act(output)
        
        return output


class NonBottleneck1D(nn.Module):
    """
    Non-bottleneck 1D residual block with factorized convolutions
    Factorizes 3x3 conv into 3x1 and 1x3 convolutions
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, 
                 dropout_prob=0.0, use_prelu=False, dilation=1):
        super(NonBottleneck1D, self).__init__()
        
        assert in_channels == out_channels, "in_channels must equal out_channels in residual block"
        
        padding = (kernel_size - 1) // 2
        
        # First factorized convolution: kx1 then 1xk
        self.conv1x1_1 = nn.Conv2d(in_channels, out_channels, 
                                   kernel_size=(kernel_size, 1), 
                                   stride=1, padding=(padding, 0), bias=True)
        
        self.act1 = nn.PReLU(out_channels) if use_prelu else nn.ReLU(inplace=True)
        
        self.conv1x2 = nn.Conv2d(out_channels, out_channels, 
                                kernel_size=(1, kernel_size), 
                                stride=1, padding=(0, padding), bias=True)
        
        self.bn1 = nn.BatchNorm2d(out_channels, eps=1e-3)
        self.act2 = nn.PReLU(out_channels) if use_prelu else nn.ReLU(inplace=True)
        
        # Second factorized convolution: kx1 then 1xk (with dilation)
        if dilation == 1:
            # No dilation
            self.conv2x1 = nn.Conv2d(out_channels, out_channels, 
                                    kernel_size=(kernel_size, 1), 
                                    stride=1, padding=(padding, 0), bias=True)
            
            self.act3 = nn.PReLU(out_channels) if use_prelu else nn.ReLU(inplace=True)
            
            self.conv2x2 = nn.Conv2d(out_channels, out_channels, 
                                    kernel_size=(1, kernel_size), 
                                    stride=1, padding=(0, padding), bias=True)
        else:
            # With dilation
            dilated_padding = padding * dilation
            self.conv2x1 = nn.Conv2d(out_channels, out_channels, 
                                    kernel_size=(kernel_size, 1), 
                                    stride=1, padding=(dilated_padding, 0),
                                    dilation=(dilation, 1), bias=True)
            
            self.act3 = nn.PReLU(out_channels) if use_prelu else nn.ReLU(inplace=True)
            
            self.conv2x2 = nn.Conv2d(out_channels, out_channels, 
                                    kernel_size=(1, kernel_size), 
                                    stride=1, padding=(0, dilated_padding),
                                    dilation=(1, dilation), bias=True)
        
        self.bn2 = nn.BatchNorm2d(out_channels, eps=1e-3)
        
        # Dropout
        self.dropout = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else None
        
        # Final activation
        self.act_final = nn.PReLU(out_channels) if use_prelu else nn.ReLU(inplace=True)
    
    def forward(self, x):
        # Save input for residual
        identity = x
        
        # First factorized conv
        output = self.conv1x1_1(x)
        output = self.act1(output)
        output = self.conv1x2(output)
        output = self.bn1(output)
        output = self.act2(output)
        
        # Second factorized conv
        output = self.conv2x1(output)
        output = self.act3(output)
        output = self.conv2x2(output)
        output = self.bn2(output)
        
        # Dropout
        if self.dropout is not None:
            output = self.dropout(output)
        
        # Residual connection
        output = output + identity
        
        # Final activation
        output = self.act_final(output)
        
        return output


class UpsamplerBlock(nn.Module):
    """
    Upsampling block using transposed convolution
    """
    def __init__(self, in_channels, out_channels):
        super(UpsamplerBlock, self).__init__()
        
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, 
                                       kernel_size=3, stride=2, 
                                       padding=1, output_padding=1, bias=True)
        
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3)
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        output = self.conv(x)
        output = self.bn(output)
        output = self.act(output)
        return output


class ERFNet_Encoder(nn.Module):
    """
    ERFNet Encoder
    """
    def __init__(self, num_classes=20, use_prelu=False):
        super(ERFNet_Encoder, self).__init__()
        
        drop = 0.3
        
        # Initial downsampling
        self.downsample1 = DownsamplerBlock(3, 16, dropout_prob=0.0, use_prelu=use_prelu)  # 1/2
        self.downsample2 = DownsamplerBlock(16, 64, dropout_prob=drop/10.0, use_prelu=use_prelu)  # 1/4
        
        # Non-bottleneck 1D layers (no dilation)
        self.layer1 = nn.ModuleList()
        for i in range(5):
            self.layer1.append(NonBottleneck1D(64, 64, kernel_size=3, 
                                              dropout_prob=drop/10.0, 
                                              use_prelu=use_prelu, dilation=1))
        
        # Downsampling to 1/8
        self.downsample3 = DownsamplerBlock(64, 128, dropout_prob=drop, use_prelu=use_prelu)  # 1/8
        
        # Dilated layers (2 groups)
        self.layer2 = nn.ModuleList()
        for i in range(2):
            self.layer2.append(NonBottleneck1D(128, 128, kernel_size=3, 
                                              dropout_prob=drop, 
                                              use_prelu=use_prelu, dilation=2))
            self.layer2.append(NonBottleneck1D(128, 128, kernel_size=3, 
                                              dropout_prob=drop, 
                                              use_prelu=use_prelu, dilation=4))
            self.layer2.append(NonBottleneck1D(128, 128, kernel_size=3, 
                                              dropout_prob=drop, 
                                              use_prelu=use_prelu, dilation=8))
            self.layer2.append(NonBottleneck1D(128, 128, kernel_size=3, 
                                              dropout_prob=drop, 
                                              use_prelu=use_prelu, dilation=16))
        
        # Classifier
        self.classifier = nn.Conv2d(128, num_classes, kernel_size=1, bias=True)
    
    def forward(self, x):
        # Downsampling
        output = self.downsample1(x)
        output = self.downsample2(output)
        
        # Non-bottleneck layers
        for layer in self.layer1:
            output = layer(output)
        
        # Downsampling
        output = self.downsample3(output)
        
        # Dilated layers
        for layer in self.layer2:
            output = layer(output)
        
        # Classification
        output = self.classifier(output)
        
        return output


class ERFNet(nn.Module):
    """
    ERFNet: Efficient Residual Factorized ConvNet
    Paper: http://www.robesafe.es/personal/eduardo.romera/pdfs/Romera17tits.pdf
    """
    def __init__(self, num_classes=20, encoder_weights=None, use_prelu=False):
        super(ERFNet, self).__init__()
        
        print('Building ERFNet...')
        
        # Encoder
        self.encoder = ERFNet_Encoder(num_classes, use_prelu)
        
        # Load pretrained encoder if provided
        if encoder_weights is not None:
            print(f'Loading encoder weights from {encoder_weights}')
            self.encoder.load_state_dict(torch.load(encoder_weights))
        
        # Remove classifier from encoder
        self.encoder.classifier = nn.Identity()
        
        # Decoder
        self.decoder = nn.ModuleList()
        
        # Upsample to 1/4
        self.decoder.append(UpsamplerBlock(128, 64))
        self.decoder.append(NonBottleneck1D(64, 64, kernel_size=3, 
                                           dropout_prob=0.0, 
                                           use_prelu=use_prelu, dilation=1))
        self.decoder.append(NonBottleneck1D(64, 64, kernel_size=3, 
                                           dropout_prob=0.0, 
                                           use_prelu=use_prelu, dilation=1))
        
        # Upsample to 1/2
        self.decoder.append(UpsamplerBlock(64, 16))
        self.decoder.append(NonBottleneck1D(16, 16, kernel_size=3, 
                                           dropout_prob=0.0, 
                                           use_prelu=use_prelu, dilation=1))
        self.decoder.append(NonBottleneck1D(16, 16, kernel_size=3, 
                                           dropout_prob=0.0, 
                                           use_prelu=use_prelu, dilation=1))
        
        # Final upsampling to original size
        self.final_conv = nn.ConvTranspose2d(16, num_classes, kernel_size=2, 
                                            stride=2, padding=0, bias=True)
        
        print('Build completed!')
    
    def forward(self, x):
        # Encoder
        output = self.encoder.downsample1(x)
        output = self.encoder.downsample2(output)
        
        for layer in self.encoder.layer1:
            output = layer(output)
        
        output = self.encoder.downsample3(output)
        
        for layer in self.encoder.layer2:
            output = layer(output)
        
        # Decoder
        for layer in self.decoder:
            output = layer(output)
        
        # Final upsampling
        output = self.final_conv(output)
        
        return output


class ERFNetModel(ERFNet):
    """Alias for parameter counting"""
    pass


if __name__ == "__main__":
    # Test the model
    print("Testing ERFNet...")
    model = ERFNet(num_classes=1, use_prelu=False)
    
    x = torch.randn(1, 3, 512, 512)
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    
    # Paper reports ~2.1M parameters for ERFNet
    print(f"\nPaper reports ~2.1M parameters")