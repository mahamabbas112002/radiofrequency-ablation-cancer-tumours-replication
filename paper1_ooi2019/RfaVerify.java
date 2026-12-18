import com.comsol.model.*;
import com.comsol.model.util.*;
import com.comsol.model.physics.*;

/** SIMPLIFIED model: constant 25 V, no pulsing, no boiling effects. Not a replication of Ooi et al. (2019). */
public class RfaVerify {
  public static void main(String[] args) throws Exception { run(); }

  static final StringBuilder LOG = new StringBuilder();
  static Model M;
  static void note(String t) { LOG.append(t).append(" || "); if (M != null) M.comments(LOG.toString()); }

  public static Model run() throws Exception {
    try { build(); } catch (Throwable ex) {
      Throwable t = ex;
      while (t != null) { note("ERROR: " + t.toString() + " " + String.valueOf(t.getMessage())); t = t.getCause(); }
    }
    return M;
  }

  static void build() throws Exception {
    Model m = ModelUtil.create("Model");
    M = m;
    ModelUtil.showProgress(false);

    // ---- parameters (assumptions are marked) ----
    String[][] p = {
      {"s0", "0.33[S/m]"}, {"k0", "0.512[W/(m*K)]"}, {"rho_t", "1060[kg/m^3]"}, {"cp_t", "3600[J/(kg*K)]"},
      {"rhoc_vap", "6e5[J/(m^3*K)]"}, {"h_fg", "2.26e6[J/kg]"}, {"beta_w", "0.71"}, {"rho_w", "1000[kg/m^3]"},
      {"Af", "7.39e39[1/s]"}, {"Ea", "2.5775e5[J/mol]"},
      {"V0", "25"}, {"dZ", "30[ohm]"}, {"t_off", "20"}, {"t_min_on", "10"},
      {"h_cool", "5646[W/(m^2*K)]"},   // ASSUMED: value the paper gives for the 100 ml/min liver models
      {"T_cool", "0[degC]"}, {"rp", "0.65[mm]"}, {"La", "3[cm]"},
      {"Rdom", "6[cm]"},                  // ASSUMED: tissue radius is not stated in the paper
      {"Z0", "100[ohm]"}               // replaced below by the computed starting impedance
    };
    for (String[] q : p) m.param().set(q[0], q[1]);

    m.component().create("comp1", true);
    m.component("comp1").geom().create("geom1", 2);
    GeomSequence g = m.component("comp1").geom("geom1");
    g.axisymmetric(true);
    g.create("c1", "Circle");
    g.feature("c1").set("r", "Rdom"); g.feature("c1").set("angle", "180"); g.feature("c1").set("rot", "-90");
    g.create("r1", "Rectangle");       // probe + shaft, cut out of the tissue
    g.feature("r1").set("size", new String[]{"rp", "Rdom+La/2"});
    g.feature("r1").set("pos", new String[]{"0", "-La/2"});
    g.create("dif1", "Difference");
    g.feature("dif1").selection("input").set("c1");
    g.feature("dif1").selection("input2").set("r1");
    g.create("pt1", "Point");          // splits the probe surface into active part and shaft
    g.feature("pt1").set("p", new String[]{"rp", "La/2"});
    g.run();

    // boundary selections by coordinates
    double rp = 0.065, half = 1.5, R = 6, e = 0.005;            // cm
    g.lengthUnit("cm"); g.run();
    box(m, "active", -e, rp + e, -half - e, half + e);           // tip and active side
    m.component("comp1").selection().create("outer", "Explicit");
    m.component("comp1").selection("outer").geom("geom1", 1);
    java.util.List<Integer> outer = new java.util.ArrayList<Integer>();
    int nb = g.getNBoundaries();
    for (int b = 1; b <= nb; b++) {
      double[][] x = vertices(m, b);
      double d0 = Math.hypot(x[0][0], x[1][0]), d1 = Math.hypot(x[0][1], x[1][1]);
      if (Math.abs(d0 - R) < 0.01 && Math.abs(d1 - R) < 0.01) outer.add(b);
    }
    int[] o = new int[outer.size()];
    for (int i = 0; i < o.length; i++) o[i] = outer.get(i);
    m.component("comp1").selection("outer").set(o);

    // temperature-dependent properties
    m.component("comp1").variable().create("var1");
    Expr v = m.component("comp1").variable("var1");
    v.set("sig", "s0*exp(0.015[1/K]*(min(T,99[degC])-37[degC]))");
    v.set("s1", "flc2hs((T-99[degC])/1[K],0.5)");     // smoothed switch at 99 C
    v.set("s2", "flc2hs((T-100[degC])/1[K],0.5)");    // smoothed switch at 100 C
    v.set("rhocp", "rho_t*cp_t*(1-s1) + 0.5*(rho_t*cp_t+rhoc_vap)*(s1-s2) + rho_w*h_fg*beta_w/1[K]*(s1-s2) + rhoc_vap*s2");
    v.set("Vapp", "V0*1[V]");

    m.component("comp1").cpl().create("intop1", "Integration");
    m.component("comp1").cpl("intop1").selection().all();
    m.component("comp1").cpl("intop1").set("axisym", true);
    m.component("comp1").variable().create("var2");
    m.component("comp1").variable("var2").set("Z", "Vapp^2/intop1(ec.Qrh)");

    // materials (values driven by the expressions above)
    Material mat = m.component("comp1").material().create("mat1", "Common");
    mat.propertyGroup("def").set("electricconductivity", new String[]{"sig"});
    mat.propertyGroup("def").set("relpermittivity", new String[]{"1"});
    mat.propertyGroup("def").set("thermalconductivity", new String[]{"k0"});   // constant: slope not given in Table 1
    mat.propertyGroup("def").set("density", "1[kg/m^3]");
    mat.propertyGroup("def").set("heatcapacity", "rho_t*cp_t/1[kg/m^3]");

    // electric currents
    m.component("comp1").physics().create("ec", "ConductiveMedia", "geom1");
    Physics ec = m.component("comp1").physics("ec");
    ec.create("pot1", "ElectricPotential", 1);
    ec.feature("pot1").selection().named("active"); ec.feature("pot1").set("V0", "Vapp");
    ec.create("gnd1", "Ground", 1); ec.feature("gnd1").selection().named("outer");

    // heat transfer (no perfusion: ex vivo tissue)
    m.component("comp1").physics().create("ht", "HeatTransfer", "geom1");
    Physics ht = m.component("comp1").physics("ht");
    ht.feature("init1").set("Tinit", "37[degC]");
    ht.create("hs1", "HeatSource", 2); ht.feature("hs1").selection().all(); ht.feature("hs1").set("Q0", "ec.Qrh");
    ht.create("hf1", "HeatFluxBoundary", 1); ht.feature("hf1").selection().named("active");
    ht.feature("hf1").set("HeatFluxType", "ConvectiveHeatFlux");
    ht.feature("hf1").set("h", "h_cool"); ht.feature("hf1").set("Text", "T_cool");
    ht.create("temp1", "TemperatureBoundary", 1); ht.feature("temp1").selection().named("outer");
    ht.feature("temp1").set("T0", "37[degC]");

    // thermal damage
    m.component("comp1").physics().create("dode", "DomainODE", "geom1");
    Physics od = m.component("comp1").physics("dode");
    od.field("dimensionless").field("Om"); od.field("dimensionless").component(new String[]{"Om"});
    od.feature("dode1").set("f", "Af*exp(-Ea/(R_const*T))*1[s]");
    od.feature("dode1").set("da", "1");

    // mesh: fine near the probe
    MeshSequence mesh = m.component("comp1").mesh().create("mesh1");
    mesh.create("edg1", "Edge"); mesh.feature("edg1").selection().named("active");
    mesh.feature("edg1").create("size1", "Size");
    mesh.feature("edg1").feature("size1").set("custom", "on");
    mesh.feature("edg1").feature("size1").set("hmax", "0.03");
    mesh.create("ftri1", "FreeTri");
    mesh.feature("size").set("custom", "on");
    mesh.feature("size").set("hmax", "0.3");
    mesh.feature("size").set("hgrad", "1.15");
    mesh.run();

    // study: first 0.01 s to get the starting impedance, then the full run
    m.study().create("std1");
    m.study("std1").create("time", "Transient");
    m.study("std1").feature("time").set("tlist", "0 0.01");
    m.study("std1").run();
    m.result().numerical().create("gz", "EvalGlobal");
    m.result().numerical("gz").set("expr", new String[]{"Z"});
    double[][] z = m.result().numerical("gz").getReal();
    double z0 = z[0][z[0].length - 1];
    m.param().set("Z0", z0 + "[ohm]");
    note("Starting impedance (ohm): " + z0);

    String tend = "720";   // seconds; ASSUMED duration, not stated in the paper
    m.study("std1").feature("time").set("tlist", "range(0,10," + tend + ")");
    m.study("std1").run();

    // ---- results ----
    m.result().numerical("gz").set("expr", new String[]{"t", "Z", "Z", "Z"});
    double[][] s = m.result().numerical("gz").getReal();
    int pulses = 1;
    for (int i = 1; i < s[3].length; i++) if (s[3][i] > 0.5 && s[3][i - 1] < 0.5) pulses++;
    note("Pulses seen (1 s sampling): " + pulses + "   final set voltage: " + s[2][s[2].length - 1]);

    double[] rs = {0.5, 1.0, 1.5, 2.0};
    for (int i = 0; i < rs.length; i++) {
      String tag = "pt" + i;
      m.result().dataset().create(tag, "CutPoint2D");
      m.result().dataset(tag).set("pointx", rs[i]);
      m.result().dataset(tag).set("pointy", 0);
      m.result().numerical().create("ev" + i, "EvalPoint");
      m.result().numerical("ev" + i).set("data", tag);
      m.result().numerical("ev" + i).set("expr", new String[]{"T"});
      m.result().numerical("ev" + i).set("unit", new String[]{"degC"});
      double[][] val = m.result().numerical("ev" + i).getReal();
      double max = -1;
      for (double x : val[0]) max = Math.max(max, x);
      note("Max temperature at " + (int) (rs[i] * 10) + " mm (C): " + max);
    }
    double edge = 0;
    for (double r = 0.07; r < 5.9; r += 0.02) {
      String tag = "d";
      if (r < 0.08) { m.result().dataset().create(tag, "CutPoint2D"); m.result().numerical().create("evd", "EvalPoint"); }
      m.result().dataset(tag).set("pointx", r); m.result().dataset(tag).set("pointy", 0);
      m.result().numerical("evd").set("data", tag);
      m.result().numerical("evd").set("expr", new String[]{"Om"});
      double[][] val = m.result().numerical("evd").getReal();
      if (val[0][val[0].length - 1] >= 4.6) edge = r;
    }
    note("Coagulation diameter at mid-probe (cm): " + 2 * edge);
    note("FINISHED");
  }

  static void set(PhysicsFeature f, int i, String name, String value) {
    f.setIndex("reInitName", name, i, 0);
    f.setIndex("reInitValue", value, i, 0);
  }

  static void box(Model m, String tag, double r0, double r1, double z0, double z1) {
    m.component("comp1").selection().create(tag, "Box");
    SelectionFeature s = m.component("comp1").selection(tag);
    s.set("entitydim", "1");
    s.set("xmin", r0); s.set("xmax", r1); s.set("ymin", z0); s.set("ymax", z1);
    s.set("condition", "inside");
  }

  /** Coordinates {r[2], z[2]} of the end points of boundary b. */
  static double[][] vertices(Model m, int b) {
    GeomSequence g = m.component("comp1").geom("geom1");
    int[][] se = g.getStartEnd();
    double[][] vc = g.getVertexCoord();
    int a = se[0][b - 1] - 1, c = se[1][b - 1] - 1;
    return new double[][]{{vc[0][a], vc[0][c]}, {vc[1][a], vc[1][c]}};
  }
}
