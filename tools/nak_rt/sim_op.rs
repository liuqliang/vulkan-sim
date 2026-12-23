// This operation exists only in the Simulator target. There is no hardware encoding.
pub enum SimEventKind {
    Call,
    CallArgument,
    Return,
    Trap,
    LocalPointer,
    GenericLoad,
    GenericStore,
    Traverse,
    Release,
    ImageLoad,
    ImageStore,
    TextureLod,
    RtAbi(String),
}
impl SimEventKind {
    pub fn parse(name: &str) -> Self {
        match name {
            "call" => Self::Call,
            "call_arg.0" => Self::CallArgument,
            "ret" => Self::Return,
            "trap" => Self::Trap,
            "local_ptr" => Self::LocalPointer,
            "ld.generic" => Self::GenericLoad,
            "st.generic" => Self::GenericStore,
            "rt_traverse" => Self::Traverse,
            "rt_release" => Self::Release,
            "image_deref_load" => Self::ImageLoad,
            "image_deref_store" => Self::ImageStore,
            "txl" => Self::TextureLod,
            _ => panic!("unsupported simulator event {name}"),
        }
    }
    fn mnemonic(&self) -> &str {
        match self {
            Self::Call => "call",
            Self::CallArgument => "call_arg.0",
            Self::Return => "ret",
            Self::Trap => "trap",
            Self::LocalPointer => "local_ptr",
            Self::GenericLoad => "ld.generic",
            Self::GenericStore => "st.generic",
            Self::Traverse => "rt_traverse",
            Self::Release => "rt_release",
            Self::ImageLoad => "image_deref_load",
            Self::ImageStore => "image_deref_store",
            Self::TextureLod => "txl",
            Self::RtAbi(name) => name,
        }
    }
}
pub struct OpSimEvent {
    pub kind: SimEventKind,
    pub inputs: Vec<Src>,
    pub outputs: Vec<Dst>,
}
impl AsSlice<Src> for OpSimEvent {
    type Attr = SrcType;
    fn as_slice(&self) -> &[Src] {
        &self.inputs
    }
    fn as_mut_slice(&mut self) -> &mut [Src] {
        &mut self.inputs
    }
    fn attrs(&self) -> SrcTypeList {
        SrcTypeList::Uniform(SrcType::SSA)
    }
}
impl AsSlice<Dst> for OpSimEvent {
    type Attr = DstType;
    fn as_slice(&self) -> &[Dst] {
        &self.outputs
    }
    fn as_mut_slice(&mut self) -> &mut [Dst] {
        &mut self.outputs
    }
    fn attrs(&self) -> DstTypeList {
        DstTypeList::Uniform(DstType::Vec)
    }
}
impl DisplayOp for OpSimEvent {
    fn fmt_op(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sim.{}", self.kind.mnemonic())?;
        for src in &self.inputs {
            write!(f, " {}", src)?;
        }
        Ok(())
    }
}
impl_display_for_op!(OpSimEvent);
