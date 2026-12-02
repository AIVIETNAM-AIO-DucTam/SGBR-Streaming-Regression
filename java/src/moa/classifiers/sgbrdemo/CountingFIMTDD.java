package moa.classifiers.sgbrdemo;

import com.yahoo.labs.samoa.instances.Instance;
import java.util.concurrent.atomic.DoubleAdder;
import java.util.concurrent.atomic.LongAdder;
import moa.classifiers.trees.FIMTDD;

/**
 * FIMTDD that counts how often it is trained (poster demonstration D-W2(a), spec K-3).
 *
 * Learning is unchanged: every call goes straight to FIMTDD. The counters are static, so they add up
 * over all copies of the tree inside an ensemble, across the threads the ensembles use. At JVM exit
 * one line is printed to stderr (captured in java.log):
 *   SGBRDEMO_COUNTS {"learn_calls": n, "calls_weight_not_1": n, "weight_sum": w}
 */
public class CountingFIMTDD extends FIMTDD {

    private static final long serialVersionUID = 1L;
    private static final LongAdder CALLS = new LongAdder();
    private static final LongAdder NOT_UNIT = new LongAdder();
    private static final DoubleAdder WEIGHT = new DoubleAdder();

    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> System.err.println(
                "SGBRDEMO_COUNTS {\"learn_calls\": " + CALLS.sum() + ", \"calls_weight_not_1\": " + NOT_UNIT.sum()
                        + ", \"weight_sum\": " + WEIGHT.sum() + "}")));
    }

    @Override
    public void trainOnInstanceImpl(Instance inst) {
        CALLS.increment();
        if (inst.weight() != 1.0) {
            NOT_UNIT.increment();
        }
        WEIGHT.add(inst.weight());
        super.trainOnInstanceImpl(inst);
    }
}
