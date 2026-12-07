# DWT
class WNN(nn.Module):
    def __init__(self, in_channels=5, num_classes=2):
        super().__init__()
        lp = torch.tensor([1.0, 1.0]) / 2**0.5
        hp = torch.tensor([1.0, -1.0]) / 2**0.5

        self.register_buffer("low_pass", lp.view(1, 1, 2).repeat(in_channels, 1, 1))
        self.register_buffer("high_pass", hp.view(1, 1, 2).repeat(in_channels, 1, 1))
        self.in_channels = in_channels

        self.high1_proj = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=in_channels,
            bias=False
        )

        self.encoder = nn.Sequential(
            nn.Conv1d(15, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        # 1-level DWT
        if x.shape[-1] % 2 != 0:
            x = F.pad(x, (0, 1), mode="reflect")
            
        low1 = F.conv1d(x, self.low_pass, stride=2, groups=self.in_channels)
        high1 = F.conv1d(x, self.high_pass, stride=2, groups=self.in_channels)
        
        # 2-level DWT
        if low1.shape[-1] % 2 != 0:
            low1 = F.pad(low1, (0, 1), mode="reflect")
        low2 = F.conv1d(low1, self.low_pass, stride=2, groups=self.in_channels)
        high2 = F.conv1d(low1, self.high_pass, stride=2, groups=self.in_channels)

        high1_down = F.avg_pool1d(high1, kernel_size=2, stride=2, ceil_mode=True)

        x = torch.cat([high1_down, low2, high2], dim=1)  # (B, 15, T/4)
        x = self.encoder(x)

        mean = x.mean(dim=-1)
        std = x.std(dim=-1)
        feat = torch.cat([mean, std], dim=1)
        out = self.classifier(feat)
        
        return out
#------------------------------------------------------------------------------
# Wavelet Function (SA-DWT)
# Filter Length = 4 (sym2, bior3.1, rbio3.1)
class WNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Replaceable with any length-4 wavelet (in ('')): sym2, bior3.1, rbio3.1
        wavelet = pywt.Wavelet('sym2')
        assert wavelet.dec_len == 4
        self.register_buffer('lo', torch.tensor(wavelet.dec_lo[::-1], dtype=torch.float32), persistent=False)
        self.register_buffer('hi', torch.tensor(wavelet.dec_hi[::-1], dtype=torch.float32), persistent=False)

        self.encoder = nn.Sequential(
            nn.Conv1d(10, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def f_dwt(self, x):
        """
        x: (B, C, T) -> A, D: (B, C-1, T)  (spectral axis, stride 1)
        """
        x = F.pad(x, (0, 0, 1, 1))      # zero-pad 1 on both sides of the channel axis -> (B, C+2, T)
        n = x.shape[1] - 3
        c1 = x[:, 0:n, :]
        c2 = x[:, 1:n+1, :]
        c3 = x[:, 2:n+2, :]
        c4 = x[:, 3:n+3, :]
        A = self.lo[0]*c1 + self.lo[1]*c2 + self.lo[2]*c3 + self.lo[3]*c4
        D = self.hi[0]*c1 + self.hi[1]*c2 + self.hi[2]*c3 + self.hi[3]*c4
        return A, D

    def forward(self, x):
        """
        x: (B, 5, T)
        """
        A1, D1 = self.f_dwt(x)     # 1-Level F-DWT: (B,4,T)
        A2, D2 = self.f_dwt(A1)    # 2-Level F-DWT: (B,3,T)

        feat = torch.cat([D1, A2, D2], dim=1)  # (B,10,T)
        x = self.encoder(feat)  # (B,64,T)

        mean = x.mean(dim=-1)
        std = x.std(dim=-1)
        stat = torch.cat([mean, std], dim=1)  # (B,128)

        out = self.classifier(stat)
        return out

#------------------------------------------------------------------------------
# Filter Length = 6 (coif1, sym3, bior1.3, bior2.2, rbio1.3, rbio2.2)
class WNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Replaceable with any length-6 wavelet (in ('')): coif1, sym3, bior1.3, bior2.2, rbio1.3, rbio2.2
        wavelet = pywt.Wavelet('sym3')
        assert wavelet.dec_len == 6
        self.register_buffer('lo', torch.tensor(wavelet.dec_lo[::-1], dtype=torch.float32), persistent=False)
        self.register_buffer('hi', torch.tensor(wavelet.dec_hi[::-1], dtype=torch.float32), persistent=False)

        self.encoder = nn.Sequential(
            nn.Conv1d(10, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def f_dwt(self, x):
        """
        x: (B, C, T) -> A, D: (B, C-1, T)  (spectral axis, stride 1)
        """
        x = F.pad(x, (0, 0, 2, 2))      # zero-pad 2 on both sides of the channel axis -> (B, C+4, T)
        n = x.shape[1] - 5
        c1 = x[:, 0:n, :]
        c2 = x[:, 1:n+1, :]
        c3 = x[:, 2:n+2, :]
        c4 = x[:, 3:n+3, :]
        c5 = x[:, 4:n+4, :]
        c6 = x[:, 5:n+5, :]
        A = (self.lo[0]*c1 + self.lo[1]*c2 + self.lo[2]*c3
             + self.lo[3]*c4 + self.lo[4]*c5 + self.lo[5]*c6)
        D = (self.hi[0]*c1 + self.hi[1]*c2 + self.hi[2]*c3
             + self.hi[3]*c4 + self.hi[4]*c5 + self.hi[5]*c6)
        return A, D

    def forward(self, x):
        """
        x: (B, 5, T)
        """
        A1, D1 = self.f_dwt(x)     # 1-Level F-DWT: (B,4,T)
        A2, D2 = self.f_dwt(A1)    # 2-Level F-DWT: (B,3,T)

        feat = torch.cat([D1, A2, D2], dim=1)  # (B,10,T)
        x = self.encoder(feat)  # (B,64,T)

        mean = x.mean(dim=-1)
        std = x.std(dim=-1)
        stat = torch.cat([mean, std], dim=1)  # (B,128)

        out = self.classifier(stat)
        return out
#------------------------------------------------------------------------------