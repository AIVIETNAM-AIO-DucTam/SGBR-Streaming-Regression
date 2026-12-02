package moa.classifiers.sgbrdemo;

import com.yahoo.labs.samoa.instances.Instance;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.Classifier;
import moa.classifiers.Regressor;
import moa.core.Measurement;
import moa.options.ClassOption;

/**
 * Wrapper that turns an integer instance weight k into k training calls with weight 1
 * (poster demonstration D-W2(b), an [ADAPT] ablation of spec K-3).
 *
 * OzaBag hands each member one call with weight k ~ Poisson(1). StreamingGradientBoostedTrees then
 * builds its sub-instances with weight 1, so k never reaches the trees and Oza(Sgbt) only skips
 * instances with k = 0. Wrapped as Oza(RepeatByWeight(Sgbt)), each member instead learns the instance
 * k times: the "per-instance multiple training iterations" the paper (p. 14) gives as the cost of
 * Bag(Sgbt). Predictions are passed through unchanged. The wrapper takes no seed, so the wrapped
 * learner keeps exactly the random state it has in the authors' Oza(Sgbt).
 */
public class RepeatByWeight extends AbstractClassifier implements Regressor {

    private static final long serialVersionUID = 1L;

    public ClassOption baseLearnerOption = new ClassOption("baseLearner", 'l',
            "Learner trained round(weight) times per instance.", Classifier.class,
            "meta.StreamingGradientBoostedTrees");

    protected Classifier learner;

    @Override
    public String getPurposeString() {
        return "Trains the base learner round(weight) times with weight 1 (SGBR poster demonstration D-W2).";
    }

    @Override
    public void resetLearningImpl() {
        learner = ((Classifier) getPreparedClassOption(baseLearnerOption)).copy();
        learner.resetLearning();
    }

    @Override
    public void trainOnInstanceImpl(Instance inst) {
        long k = Math.round(inst.weight());
        for (long i = 0; i < k; i++) {
            Instance single = inst.copy();
            single.setWeight(1.0);
            learner.trainOnInstance(single);
        }
    }

    @Override
    public double[] getVotesForInstance(Instance inst) {
        return learner.getVotesForInstance(inst);
    }

    @Override
    public boolean isRandomizable() {
        return false;
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return new Measurement[0];
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
    }
}
