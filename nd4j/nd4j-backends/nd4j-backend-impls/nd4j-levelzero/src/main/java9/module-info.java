open module nd4j.levelzero {
    requires nd4j.api;
    requires nd4j.common;
    requires nd4j.levelzero.preset;
    requires org.apache.commons.lang3;
    requires nd4j.cpu.api;
    requires nd4j.cpu.backend.common;
    requires org.bytedeco.javacpp;
    requires org.slf4j;
    requires static lombok;
    exports org.nd4j.linalg.levelzero.backend;
    exports org.nd4j.linalg.levelzero.bindings;
    provides org.nd4j.linalg.factory.Nd4jBackend with org.nd4j.linalg.levelzero.backend.LevelZeroBackend;
}
