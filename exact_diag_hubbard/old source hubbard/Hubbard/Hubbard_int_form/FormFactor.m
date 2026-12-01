function Mu_kqMu = FormFactor(kx,ky,kxq,kyq,t1,t2,phi,lattice)
%lattice = 1 honey, lattice = 0 square

[B0,B1,B2,B3,Bnorm] = B_hon_sqr(kxq,kyq,t1,t2,phi,lattice);
Thetakq = acos(B3./Bnorm);
Phikq = atan(B2./B1);


[B0,B1,B2,B3,Bnorm] = B_hon_sqr(kx,ky,t1,t2,phi,lattice);
Thetak = acos(B3./Bnorm);
Phik = atan(B2./B1);

Mu_kqMu = cos(0.5 .* (Thetakq - Thetak)) .* cos(Phikq - Phik) - 1i .* cos(0.5 .* (Thetakq - Thetak)) .* sin(Phikq - Phik);

end