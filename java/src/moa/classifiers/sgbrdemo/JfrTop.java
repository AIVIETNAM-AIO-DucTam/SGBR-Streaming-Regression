package moa.classifiers.sgbrdemo;

import java.io.PrintStream;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedFrame;
import jdk.jfr.consumer.RecordedMethod;
import jdk.jfr.consumer.RecordingFile;

/**
 * Summarises a Java Flight Recorder file as CSV (poster demonstration D-W2(c)).
 *
 * For every method seen in a jdk.ExecutionSample stack: "self" = samples with the method on top of the
 * stack, "total" = samples with the method anywhere in the stack (counted once per sample).
 *
 * Usage: java -cp sgbrdemo.jar moa.classifiers.sgbrdemo.JfrTop profile.jfr out.csv
 */
public class JfrTop {
    public static void main(String[] args) throws Exception {
        Map<String, long[]> counts = new HashMap<>();
        long samples = 0;
        for (RecordedEvent event : RecordingFile.readAllEvents(Paths.get(args[0]))) {
            if (!event.getEventType().getName().equals("jdk.ExecutionSample") || event.getStackTrace() == null) {
                continue;
            }
            List<RecordedFrame> frames = event.getStackTrace().getFrames();
            if (frames.isEmpty()) {
                continue;
            }
            samples++;
            Set<String> seen = new HashSet<>();
            for (int i = 0; i < frames.size(); i++) {
                RecordedMethod m = frames.get(i).getMethod();
                String name = m.getType().getName() + "." + m.getName();
                long[] c = counts.computeIfAbsent(name, key -> new long[2]);
                if (i == 0) {
                    c[0]++;
                }
                if (seen.add(name)) {
                    c[1]++;
                }
            }
        }
        try (PrintStream out = new PrintStream(args[1], "UTF-8")) {
            out.println("method,self_samples,total_samples,self_share,total_share");
            final long n = Math.max(samples, 1);
            counts.entrySet().stream()
                    .sorted((a, b) -> Long.compare(b.getValue()[1], a.getValue()[1]))
                    .forEach(e -> out.println("\"" + e.getKey() + "\"," + e.getValue()[0] + "," + e.getValue()[1] + ","
                            + (double) e.getValue()[0] / n + "," + (double) e.getValue()[1] / n));
        }
        System.out.println(samples + " execution samples -> " + args[1]);
    }
}
