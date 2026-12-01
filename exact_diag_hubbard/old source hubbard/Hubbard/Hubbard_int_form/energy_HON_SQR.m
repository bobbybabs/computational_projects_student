function Eflat = energy_HON_SQR(kx,ky,t1,t2,phi,lattice)

[B0,B1,B2,B3,Bnorm] = B_hon_sqr(kx,ky,t1,t2,phi,lattice);
clear B1;
clear B2;
clear B3;

Eflat = B0 - Bnorm;
end