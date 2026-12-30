# Quasisimple groups with an irreducible representation of degree 4, 9 or 16, and which |G|^2 divide their order.
# gap -q -o 2g swiftbot/experiments/overgroups.g   (about 45 s, needs ctbllib)
LoadPackage("ctbllib");;
G := [ ["2I",2,60],["S360x3",3,360],["S168",3,168],["S60 d3",3,60],["2.A7",4,2520],["S168x4",4,168],["S60x4",4,60],["A6 in S720x4",4,360],["Sp43",4,25920] ];;
seen := [];;
for n in AllCharacterTableNames(IsPerfect,true,IsDuplicateTable,false) do
  t := CharacterTable(n);;
  if t <> fail and Size(t)>1 then
    z := ClassPositionsOfCentre(t);;
    q := Size(t)/Sum(SizesConjugacyClasses(t){z});;
    # quasisimple: no normal subgroup outside the centre except the whole group
    ns := ClassPositionsOfNormalSubgroups(t);;
    if ForAll(ns, x -> IsSubset(z,x) or Length(x)=NrConjugacyClasses(t)) then
      for d in [4,9,16] do
        c := Filtered(Irr(t), x -> x[1]=d and Length(Intersection(ClassPositionsOfKernel(x),z))=1);;
        if Length(c)>0 then
          Add(seen,[d,n,q]);
        fi;
      od;
    fi;
  fi;
od;
Sort(seen);;
for s in seen do
  ok := Filtered(G, g -> g[2]^2=s[1] and s[3] mod g[3]^2 = 0);;
  Print(s[1]," ",s[2]," |H/Z|=",s[3]," ",Collected(Factors(s[3]))," order allows: ",List(ok,x->x[1]),"\n");
od;
Print("Clifford types: Sp(4,2) ",16*Size(Sp(4,2))," Sp(4,3) ",81*Size(Sp(4,3))," Sp(8,2) ",256*Size(Sp(8,2)),"\n");
for x in [[4,16*Size(Sp(4,2))],[9,81*Size(Sp(4,3))],[16,256*Size(Sp(8,2))],[16,4^4*Size(Sp(8,2))]] do Print(x[1]," ",List(Filtered(G,g->g[2]^2=x[1] and x[2] mod g[3]^2=0),y->y[1]),"\n"); od;
QUIT;
