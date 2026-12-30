# Lists behind step 7 and the three-block extension of paper/notes_no_transversal_entangling.md: quasisimple groups by degree, order tests,
# subgroup indices, 3-cycle characters. Run: gap -q swiftbot/experiments/overgroups_lists.g
LoadPackage("ctbllib");;
S := [["A5",60,[2,3,4]],["L27",168,[3,4]],["A6",360,[3,4]],["A7",2520,[4]],["PSp43",25920,[4]]];;
seen := [];;
for n in AllCharacterTableNames(IsPerfect,true,IsDuplicateTable,false) do
  t := CharacterTable(n);;
  if t <> fail and Size(t)>1 then
    z := ClassPositionsOfCentre(t);; q := Size(t)/Length(z);;
    ns := ClassPositionsOfNormalSubgroups(t);;
    if ForAll(ns, x -> IsSubset(z,x) or Length(x)=NrConjugacyClasses(t)) then
      for d in [4,9,16,8,27,64] do
        c := Filtered(Irr(t), x -> x[1]=d and Length(Intersection(ClassPositionsOfKernel(x),z))=1);;
        if Length(c)>0 then Add(seen,[d,n,q]); fi;
      od;
    fi;
  fi;
od;
Sort(seen);;
for s in seen do
  p := First([[4,2,2],[9,3,2],[16,4,2],[8,2,3],[27,3,3],[64,4,3]],x->x[1]=s[1]);;
  T := Filtered(S,x->p[2] in x[3]);;
  U := UnorderedTuples(T,p[3]);;
  ok := Filtered(U,u->s[3] mod Product(u,x->x[2])=0);;
  Print(s[1]," ",s[2]," ",Collected(Factors(s[3]))," :: ",List(ok,u->List(u,x->x[1])),"\n");
od;
for m in [4,8,12] do Print("Sp(",m,",2) ",Collected(Factors(Size(Sp(m,2)))),"\n"); od;
Print("Sp(4,3) ",Collected(Factors(Size(Sp(4,3)))),"\n");
for x in [["2.A10",16],["2.A11",16],["2.Alt(15)",64]] do t:=CharacterTable(x[1]);;
 fus:=Filtered([1..NrConjugacyClasses(t)],i->OrdersClassRepresentatives(t)[i]=3);;
 cc:=SizesCentralizers(t);;
 Print(x," order-3 class values, centralizer orders: ",List(Filtered(Irr(t),c->c[1]=x[2] and Length(ClassPositionsOfKernel(c))=1),c->List(fus,i->[c[i],cc[i]])),"\n"); od;
for g in [AlternatingGroup(5),AlternatingGroup(6),AlternatingGroup(7),PSL(2,7)] do
 Print(Size(g)," indices ",Set(List(ConjugacyClassesSubgroups(g),c->Size(g)/Size(Representative(c)))),"\n"); od;
g:=PSp(4,3);; Print("PSp43 maximal ",List(MaximalSubgroupClassReps(g),m->Size(g)/Size(m)),"\n");
QUIT;
