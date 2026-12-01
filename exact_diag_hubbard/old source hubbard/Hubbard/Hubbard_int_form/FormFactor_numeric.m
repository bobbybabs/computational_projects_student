function Mu_kqMu = FormFactor_numeric(kx,ky,qx,qy,t1,t2,phi,lattice)
I = eye(2);
sigma1 = [0 1;1 0];
sigma2 = [0 -1i;1i 0];
sigma3 = [1 0;0 -1];


[B0,B1,B2,B3,Bnorm] = B_hon_sqr(kx + qx,ky + qy,t1,t2,phi,lattice);
clear Bnorm;
H_kq = B0 * I + B1 * sigma1 + B2 * sigma2 + B3 * sigma3;
[evec,~] = eig(H_kq);
Eveckq = evec(:,1);
clear evec;
clear H_kq;

[B0,B1,B2,B3,Bnorm] = B_hon_sqr(kx,ky,t1,t2,phi,lattice);
clear Bnorm;
H_k = B0 * I + B1 * sigma1 + B2 * sigma2 + B3 * sigma3;
[evec,~] = eig(H_k);
Eveck = evec(:,1);
clear evec;
clear H_k;

Mu_kqMu = Eveckq' * Eveck;

end