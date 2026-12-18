import com.comsol.model.*;
import com.comsol.model.util.*;
import com.comsol.model.physics.*;
/** 2D RFA model for the Bhutta et al. (2024) setup. ASSUMED (not in the paper): 6x6 cm domain, 1 cm needle from the
 *  top centre, 22 V, top edge insulated, other edges 0 V and 37 C, sigma 0.3 S/m, k 0.5 W/mK, perfusion 0.0064 1/s. */
public class Bhutta2D {
  public static void main(String[] a) throws Exception { run(); }
  public static Model run() throws Exception {
    Model m = ModelUtil.create("Model");
    String note = "";
    try {
      String[][] p = {{"sig","0.3[S/m]"},{"kt","0.5[W/(m*K)]"},{"wb","0.0064[1/s]"},{"rho_t","1060[kg/m^3]"},{"cp_t","3600[J/(kg*K)]"},
                      {"rho_b","1000[kg/m^3]"},{"cp_b","4180[J/(kg*K)]"},{"V0","22[V]"},{"W","6[cm]"},{"Ln","1[cm]"}};
      for (String[] q : p) m.param().set(q[0], q[1]);
      m.component().create("comp1", true);
      m.component("comp1").geom().create("geom1", 2);
      GeomSequence g = m.component("comp1").geom("geom1");
      g.create("sq", "Square"); g.feature("sq").set("size", "W"); g.feature("sq").set("pos", new String[]{"0", "-W"});
      g.create("ls", "LineSegment");
      g.feature("ls").set("specify1", "coord"); g.feature("ls").set("coord1", new String[]{"W/2", "0"});
      g.feature("ls").set("specify2", "coord"); g.feature("ls").set("coord2", new String[]{"W/2", "-Ln"});
      g.lengthUnit("cm");
      g.run();
      g.run("fin");
      int nb = g.getNBoundaries();
      java.util.List<Integer> needle = new java.util.ArrayList<Integer>(), top = new java.util.ArrayList<Integer>(), side = new java.util.ArrayList<Integer>();
      for (int b = 1; b <= nb; b++) {
        int[][] se = g.getStartEnd(); double[][] vc = g.getVertexCoord();
        int s0 = se[0][b-1]-1, s1 = se[1][b-1]-1;
        double x0 = vc[0][s0], y0 = vc[1][s0], x1 = vc[0][s1], y1 = vc[1][s1];
        if (Math.abs(x0-3) < 1e-6 && Math.abs(x1-3) < 1e-6) needle.add(b);
        else if (Math.abs(y0) < 1e-6 && Math.abs(y1) < 1e-6) top.add(b);
        else side.add(b);
      }
      m.component("comp1").selection().create("needle", "Explicit"); m.component("comp1").selection("needle").geom("geom1", 1);
      m.component("comp1").selection("needle").set(toArr(needle));
      m.component("comp1").selection().create("walls", "Explicit"); m.component("comp1").selection("walls").geom("geom1", 1);
      m.component("comp1").selection("walls").set(toArr(side));
      note += "boundaries needle=" + needle + " top=" + top + " walls=" + side + " | ";

      m.component("comp1").physics().create("ec", "ConductiveMedia", "geom1");
      note += "ec features " + java.util.Arrays.toString(m.component("comp1").physics("ec").feature().tags()) + " | ";
      m.component("comp1").physics("ec").feature("cucns1").set("sigma_mat", "userdef");
      m.component("comp1").physics("ec").feature("cucns1").set("sigma", new String[]{"sig","0","0","0","sig","0","0","0","sig"});
      m.component("comp1").physics("ec").feature("cucns1").set("epsilonr_mat", "userdef");
      m.component("comp1").physics("ec").create("pot1", "ElectricPotential", 1);
      m.component("comp1").physics("ec").feature("pot1").selection().named("needle");
      m.component("comp1").physics("ec").feature("pot1").set("V0", "V0");
      m.component("comp1").physics("ec").create("gnd1", "Ground", 1);
      m.component("comp1").physics("ec").feature("gnd1").selection().named("walls");

      m.component("comp1").physics().create("ht", "HeatTransfer", "geom1");
      Physics ht = m.component("comp1").physics("ht");
      ht.feature("solid1").set("k_mat", "userdef"); ht.feature("solid1").set("k", new String[]{"kt","0","0","0","kt","0","0","0","kt"});
      ht.feature("solid1").set("rho_mat", "userdef"); ht.feature("solid1").set("rho", "rho_t");
      ht.feature("solid1").set("Cp_mat", "userdef"); ht.feature("solid1").set("Cp", "cp_t");
      ht.feature("init1").set("Tinit", "37[degC]");
      ht.create("hs1", "HeatSource", 2); ht.feature("hs1").selection().all();
      ht.feature("hs1").set("Q0", "ec.Qrh + rho_b*cp_b*wb*(310.15[K]-T)");
      ht.create("temp1", "TemperatureBoundary", 1); ht.feature("temp1").selection().named("walls"); ht.feature("temp1").set("T0", "37[degC]");

      MeshSequence mesh = m.component("comp1").mesh().create("mesh1");
      mesh.create("ftri1", "FreeTri");
      mesh.feature("size").set("hauto", 3);
      mesh.run();
      m.study().create("std1"); m.study("std1").create("time", "Transient");
      m.study("std1").feature("time").set("tlist", "range(0,5,600)");
      m.study("std1").run();

      m.result().create("pg", "PlotGroup2D"); m.result("pg").label("Temperature at 600 s");
      m.result("pg").set("data", "dset1"); m.result("pg").set("looplevel", new int[]{121});
      m.result("pg").create("surf1", "Surface"); m.result("pg").feature("surf1").set("expr", "T");
      m.result("pg").feature("surf1").set("unit", "degC"); m.result("pg").feature("surf1").set("colortable", "Rainbow");
      m.result().dataset().create("pt", "CutPoint2D");
      m.result().dataset("pt").set("pointx", 3.0); m.result().dataset("pt").set("pointy", -0.95);
      m.result().numerical().create("mx", "EvalPoint");
      m.result().numerical("mx").set("data", "pt");
      m.result().numerical("mx").set("expr", new String[]{"T"}); m.result().numerical("mx").set("unit", new String[]{"degC"});
      double[][] r = m.result().numerical("mx").getReal();
      note += "T near needle tip at 600 s (C): " + r[0][r[0].length-1];
    } catch (Throwable t) { note += "ERROR " + t; Throwable c = t.getCause(); while (c != null) { note += " | " + c; c = c.getCause(); } }
    m.comments(note);
    return m;
  }
  static int[] toArr(java.util.List<Integer> l) { int[] o = new int[l.size()]; for (int i = 0; i < o.length; i++) o[i] = l.get(i); return o; }
}
