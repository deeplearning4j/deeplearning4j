open module nd4j.hexagon {
    requires nd4j.api;
    requires nd4j.common;
    requires nd4j.cpu.api;
    requires transitive nd4j.hexagon.preset;
    requires org.bytedeco.javacpp;
    requires org.slf4j;
    requires static lombok;
    exports org.nd4j.linalg.hexagon;
    exports org.nd4j.linalg.hexagon.ops;
    exports org.nd4j.linalg.hexagon.bindings;
    provides org.nd4j.linalg.factory.Nd4jBackend with org.nd4j.linalg.hexagon.HexagonBackend;
}
